import torch
from lightning.pytorch.callbacks import Callback


class ABKController:
    """Schedule rollout probability ``pB`` and rollout depth ``K``.

    This controller implements the part generator's released A/B/K curriculum.
    It first raises ``pB`` at ``K=1``, transitions to ``K=2``, resumes raising
    ``pB``, and only then increases ``K``. Updates are monotonic: instability
    freezes a step instead of rolling either variable back.
    """
    def __init__(
        self,
        pB_init=0.1,
        K_init=1,
        pB_min=0.1,
        pB_max=0.8,
        K_min=1,
        K_max=5,
        ema_beta=0.95,
        pB_transition=0.5,
        pB_target=0.8,
        pB_kstage_min=0.7,
        dp_step=0.04,
        warmup_updates=8,
        cooldown_pb_updates=10,
        cooldown_k_updates=50,
        # Validation-loss EMA plateaus gate rollout-probability increases.
        val_ema_beta=0.9,
        val_rel_improve_eps=0.01,
        val_plateau_patience=6,
        pB_G_threshold=5.0,
        G_addK=1.5,
        R_addK=0.1,
        R_den_floor=0.3,
        k_pass_patience=3,
        # Retained for old configs; rollback is disabled, so these are unused.
        emergency_pB_drop=0.05,
        emergency_abnormal_patience=2,
    ):
        """Initialize the fixed curriculum thresholds and state.

        Args:
            pB_init: Initial probability of using rollout predictions.
            K_init: Initial number of rollout denoising steps.
            pB_min: Lower bound retained for checkpoint/config compatibility.
            pB_max: Maximum rollout probability.
            K_min: Lower rollout-depth bound retained for compatibility.
            K_max: Maximum rollout depth.
            ema_beta: EMA coefficient for gap metrics ``G`` and ``R``.
            pB_transition: Probability at which the controller moves from
                ``K=1`` toward ``K=2``.
            pB_target: Probability reached before the K-only stage.
            pB_kstage_min: Compatibility parameter retained in controller state.
            dp_step: Additive probability increment per accepted update.
            warmup_updates: Updates required before any curriculum increase.
            cooldown_pb_updates: Cooldown after increasing ``pB``.
            cooldown_k_updates: Cooldown after increasing ``K``.
            val_ema_beta: EMA coefficient for validation loss.
            val_rel_improve_eps: Relative-improvement value below which a
                validation update counts toward a plateau.
            val_plateau_patience: Consecutive low-improvement updates required.
            pB_G_threshold: Maximum rollout/teacher-forcing gap ``G`` permitted
                for a curriculum increase.
            G_addK: Compatibility threshold retained in controller state.
            R_addK: Maximum floored relative degradation permitted to raise K.
            R_den_floor: Denominator floor in ``R_gate``; ``0.3`` prevents
                small late-stage losses from inflating the ratio.
            k_pass_patience: Consecutive successful K gates required.
            emergency_pB_drop: Unused rollback setting retained for old configs.
            emergency_abnormal_patience: Unused rollback patience retained for
                old configs.

        Notes:
            These defaults are training-protocol constants. Changing them alters
            the released curriculum and may change learned model behavior.
        """
        self.pB = float(pB_init)
        self.K = int(K_init)

        self.pB_min, self.pB_max = pB_min, pB_max
        self.K_min, self.K_max = K_min, K_max

        self.ema_beta = ema_beta
        self.G_ema = None
        self.R_ema = None

        self.pB_transition = float(pB_transition)
        self.pB_target = float(pB_target)
        self.pB_kstage_min = float(pB_kstage_min)
        self.dp_step = float(dp_step)

        self.val_ema_beta = float(val_ema_beta)
        self.val_rel_improve_eps = float(val_rel_improve_eps)
        self.val_plateau_patience = int(val_plateau_patience)
        self.pB_G_threshold = float(pB_G_threshold)
        self.G_addK = G_addK
        self.R_addK = R_addK
        self.R_den_floor = float(R_den_floor)
        self.k_pass_patience = int(k_pass_patience)
        self.k_pass_count = 0

        # Preserve legacy state fields without re-enabling rollback behavior.
        self.emergency_pB_drop = float(emergency_pB_drop)
        self.emergency_abnormal_patience = int(emergency_abnormal_patience)

        self.warmup_updates = int(warmup_updates)
        self.cooldown_pb_updates = int(cooldown_pb_updates)
        self.cooldown_k_updates = int(cooldown_k_updates)
        self.update_count = 0
        self.cooldown_left = 0
        self.abnormal_count = 0

        # Stages fix K at 1, wait to enter K=2, raise pB at K=2, then raise K.
        self.stage = "PB_K1"
        self.val_loss_ema = None
        self.val_prev_ema = None
        self.val_low_improve_count = 0
        self.last_val_plateau = False
        self.R_raw_ema = None
        self.R_gate_ema = None

    @property
    def stage_idx(self):
        if self.stage == "PB_K1":
            return 0
        if self.stage == "WAIT_K2":
            return 1
        if self.stage == "PB_K2":
            return 2
        return 3

    def _ema_update(self, old, new: float):
        if old is None:
            return float(new)
        b = self.ema_beta
        return b * old + (1.0 - b) * float(new)

    def _allow_increase_common(self, stable_flag: bool):
        # Every increase requires stability, completed warmup, and no cooldown.
        return (
            stable_flag
            and (self.update_count >= self.warmup_updates)
            and (self.cooldown_left == 0)
        )

    def _val_plateau_ready(self, val_loss: float | None):
        # A plateau requires repeated EMA-relative improvements below threshold.
        if val_loss is None:
            return False
        v = float(val_loss)
        self.val_loss_ema = self._ema_update(self.val_loss_ema, v) if self.val_loss_ema is not None else v

        if self.val_prev_ema is None:
            self.val_prev_ema = float(self.val_loss_ema)
            return False

        prev = float(self.val_prev_ema)
        cur = float(self.val_loss_ema)
        rel_improve = (prev - cur) / (abs(prev) + 1e-8)
        self.val_prev_ema = cur

        if rel_improve < self.val_rel_improve_eps:
            self.val_low_improve_count += 1
        else:
            self.val_low_improve_count = 0
        return self.val_low_improve_count >= self.val_plateau_patience

    def _on_raise_pb(self):
        # Reset all gates before the shorter probability cooldown.
        self.cooldown_left = self.cooldown_pb_updates
        self.val_low_improve_count = 0
        self.k_pass_count = 0

    def _on_raise_k(self):
        # K changes use the longer cooldown because they are more disruptive.
        self.cooldown_left = self.cooldown_k_updates
        self.val_low_improve_count = 0
        self.k_pass_count = 0

    def update(self, LA, LBk, LBk1=None, stable_flag=True, val_loss: float | None = None):
        """Consume loss measurements and advance the monotonic curriculum.

        Args:
            LA: Scalar teacher-forcing loss.
            LBk: Scalar rollout loss at the current depth K.
            LBk1: Optional scalar rollout loss at depth K+1.
            stable_flag: Whether the current training state passed stability
                checks. ``False`` freezes this update.
            val_loss: Optional scalar validation loss for plateau detection.

        Returns:
            Tuple ``(pB, K, G_ema, R_ema)``. Here ``G = LBk / LA`` measures the
            rollout-to-teacher-forcing gap and ``R = (LBk1 - LBk) / LBk``
            measures degradation from one additional rollout step.

        Notes:
            K gating uses ``R_gate = (LBk1 - LBk) / max(LBk, R_den_floor)``
            so small late-stage losses cannot mechanically inflate the ratio.
        """
        eps = 1e-8
        LA = float(LA)
        LBk = float(LBk)
        G = LBk / (LA + eps)
        self.update_count += 1
        if LBk1 is not None:
            LBk1 = float(LBk1)
            delta = LBk1 - LBk
            R = delta / (LBk + eps)
            R_gate = delta / (max(LBk, self.R_den_floor) + eps)
        else:
            R = None
            R_gate = None

        self.G_ema = self._ema_update(self.G_ema, G)
        if R is not None:
            self.R_raw_ema = self._ema_update(self.R_raw_ema, R)
            self.R_gate_ema = self._ema_update(self.R_gate_ema, R_gate)
            self.R_ema = self._ema_update(self.R_ema, R)

        if self.cooldown_left > 0:
            self.cooldown_left -= 1

        # Instability freezes this update; the released schedule never regresses.
        if not stable_flag:
            self.abnormal_count += 1
            self.k_pass_count = 0
            return self.pB, self.K, self.G_ema, self.R_ema
        self.abnormal_count = 0

        allow_increase = self._allow_increase_common(stable_flag=True)
        val_plateau = self._val_plateau_ready(val_loss)
        self.last_val_plateau = val_plateau

        if self.stage == "PB_K1":
            # Stage 1 holds K=1 while increasing rollout probability.
            self.K = 1
            can_raise_base = (
                allow_increase
                and val_plateau
                and (self.G_ema is not None)
                and (self.G_ema <= self.pB_G_threshold)
            )
            # Continue raising pB until the configured transition threshold.
            if can_raise_base and self.pB < self.pB_transition:
                self.pB = min(self.pB_target, self.pB + self.dp_step)
                self.pB = float(max(self.pB_min, min(self.pB_max, self.pB)))
                self._on_raise_pb()
                return self.pB, self.K, self.G_ema, self.R_ema

            # At the threshold, hold pB until a later update can enter K=2.
            if self.pB >= self.pB_transition:
                self.stage = "WAIT_K2"

        if self.stage == "WAIT_K2":
            # The next accepted update holds pB and moves from K=1 to K=2.
            self.K = 1
            can_raise_base = (
                allow_increase
                and val_plateau
                and (self.G_ema is not None)
                and (self.G_ema <= self.pB_G_threshold)
            )
            if can_raise_base:
                self.K = min(self.K_max, 2)
                self.stage = "PB_K2"
                self._on_raise_k()
                return self.pB, self.K, self.G_ema, self.R_ema

        if self.stage == "PB_K2":
            # After the K cooldown, hold K=2 and resume increasing pB.
            self.K = min(self.K_max, 2)
            can_raise_base = (
                allow_increase
                and val_plateau
                and (self.G_ema is not None)
                and (self.G_ema <= self.pB_G_threshold)
            )
            if can_raise_base and self.pB < self.pB_target:
                self.pB = min(self.pB_target, self.pB + self.dp_step)
                self.pB = float(max(self.pB_min, min(self.pB_max, self.pB)))
                self._on_raise_pb()
                return self.pB, self.K, self.G_ema, self.R_ema
            if self.pB >= self.pB_target:
                self.stage = "K_ONLY"

        if self.stage == "K_ONLY":
            # Only the final stage holds pB at target and raises rollout depth.
            self.pB = float(max(self.pB_min, min(self.pB_max, self.pB_target)))
            can_raise_base = (
                allow_increase
                and val_plateau
                and (self.G_ema is not None)
                and (self.G_ema <= self.pB_G_threshold)
            )
            pass_gate = (
                can_raise_base
                and (self.R_gate_ema is not None)
                and (self.R_gate_ema <= self.R_addK)
                and self.K < self.K_max
            )
            if pass_gate:
                self.k_pass_count += 1
                if self.k_pass_count >= self.k_pass_patience:
                    self.K += 1
                    self._on_raise_k()
            else:
                self.k_pass_count = 0

        return self.pB, self.K, self.G_ema, self.R_ema


class StabilityMonitor:
    """Track batch anomalies and persistent epoch-level loss spikes.

    Batch updates provide a numeric/spike guard. Epoch loss trends are the
    primary curriculum stability signal and require repeated relative spikes
    before marking training unstable.
    """
    def __init__(self, beta=0.95, spike_k=5.0, epoch_beta=0.9, epoch_rel_spike_th=0.1, epoch_bad_patience=6):
        self.beta = beta
        self.spike_k = spike_k
        self.epoch_beta = float(epoch_beta)
        self.epoch_rel_spike_th = float(epoch_rel_spike_th)
        self.epoch_bad_patience = int(epoch_bad_patience)

        self.L_ema = None
        self.D_ema = None
        self.flag = True  # batch-level last flag (for hard fallback)

        self.epoch_loss_ema = None
        self.prev_epoch_loss_ema = None
        self.epoch_bad_count = 0
        self.last_epoch_stable = True
        self.last_epoch_rel_change = 0.0
        self.last_epoch_loss = None

    def reset_epoch(self):
        # Keep for compatibility with callers; no per-epoch counters needed now.
        return

    def epoch_unstable_ratio(self):
        # Kept for compatibility/logging. Under trend mode we expose binary unstable marker.
        return 0.0 if self.last_epoch_stable else 1.0

    def epoch_stable_flag(self):
        return bool(self.last_epoch_stable)

    def update(self, L_cur):
        """Update the batch-level EMA spike guard.

        Args:
            L_cur: Scalar batch loss.

        Returns:
            ``False`` for non-finite loss or a spike above
            ``L_ema + spike_k * D_ema``; otherwise ``True``.
        """
        import math

        L_cur = float(L_cur)
        stable = True
        if not math.isfinite(L_cur):
            stable = False

        if self.L_ema is None:
            self.L_ema = L_cur
            self.D_ema = 0.0
            self.flag = stable
            return self.flag

        dev = abs(L_cur - self.L_ema)
        if self.D_ema > 0 and (L_cur > self.L_ema + self.spike_k * self.D_ema):
            stable = False

        self.L_ema = self.beta * self.L_ema + (1 - self.beta) * L_cur
        self.D_ema = self.beta * self.D_ema + (1 - self.beta) * dev
        self.flag = stable
        return self.flag

    def update_epoch_loss(self, epoch_loss):
        """Update the persistent epoch-trend stability decision.

        Args:
            epoch_loss: Scalar mean training loss for one epoch.

        Returns:
            Boolean stability flag combining the batch numeric guard and the
            configured epoch-spike patience.
        """
        import math

        loss = float(epoch_loss)
        self.last_epoch_loss = loss

        # Hard fail on invalid epoch statistics.
        if not math.isfinite(loss):
            self.last_epoch_stable = False
            self.epoch_bad_count = self.epoch_bad_patience
            return self.last_epoch_stable

        if self.epoch_loss_ema is None:
            self.epoch_loss_ema = loss
            self.prev_epoch_loss_ema = loss
            # For the first epoch-level sample, defer to batch-level hard guard.
            self.last_epoch_rel_change = 0.0
            self.last_epoch_stable = bool(self.flag)
            return self.last_epoch_stable

        prev = float(self.prev_epoch_loss_ema)
        # Compare current epoch mean loss against previous EMA to avoid over-smoothing.
        rel_change = (loss - prev) / (abs(prev) + 1e-8)
        self.epoch_loss_ema = self.epoch_beta * self.epoch_loss_ema + (1.0 - self.epoch_beta) * loss
        self.prev_epoch_loss_ema = float(self.epoch_loss_ema)
        self.last_epoch_rel_change = float(rel_change)

        if rel_change > self.epoch_rel_spike_th:
            self.epoch_bad_count += 1
        else:
            self.epoch_bad_count = 0

        # Combine trend condition with hard batch-level numeric guard.
        trend_ok = self.epoch_bad_count < self.epoch_bad_patience
        self.last_epoch_stable = bool(trend_ok and self.flag)
        return self.last_epoch_stable


class CurriculumAwareEarlyStopping(Callback):
    """Delay validation early stopping until every curriculum reaches its cap."""
    def __init__(self, monitor="val/loss", mode="min", patience=100, min_delta=0.0, verbose=True):
        super().__init__()
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.monitor = monitor
        self.mode = mode
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.verbose = verbose
        self.curriculum_done = False
        self.wait_count = 0
        self.best_score = None

    def _is_curriculum_done(self, pl_module):
        if not hasattr(pl_module, "cntrl"):
            return False
        for c in pl_module.cntrl:
            if c.pB < c.pB_max or c.K < c.K_max:
                return False
        return True

    def _is_improvement(self, current):
        if self.best_score is None:
            return True
        if self.mode == "min":
            return current < (self.best_score - self.min_delta)
        return current > (self.best_score + self.min_delta)

    def on_validation_end(self, trainer, pl_module):
        """Update patience after all controllers reach maximum ``pB`` and K.

        Args:
            trainer: Lightning trainer providing ``callback_metrics`` and the
                mutable ``should_stop`` flag.
            pl_module: Lightning module exposing an iterable ``cntrl`` of
                :class:`ABKController` objects.
        """
        if not self.curriculum_done:
            self.curriculum_done = self._is_curriculum_done(pl_module)
            if self.curriculum_done and self.verbose:
                print("[EarlyStopping] Curriculum reached max (all pB/K). Start patience counting.")
            else:
                return

        metrics = trainer.callback_metrics
        if self.monitor not in metrics:
            return
        current = metrics[self.monitor]
        if current is None:
            return
        current = float(current.detach().cpu() if torch.is_tensor(current) else current)

        if self._is_improvement(current):
            self.best_score = current
            self.wait_count = 0
        else:
            self.wait_count += 1
            if self.wait_count >= self.patience:
                if self.verbose:
                    print(f"[EarlyStopping] Stop: no improvement in {self.patience} checks after curriculum done.")
                trainer.should_stop = True
