import sys
sys.path.append('.')

import copy
import json
import math
import os
import statistics
from collections import deque
from os.path import join as pjoin

import torch
import torch.distributed as dist
try:
    import wandb
except ModuleNotFoundError:  # wandb optional: no-op shim (we run WANDB_MODE=offline)
    class _WandbStub:
        def init(self, *a, **k):
            pass
        def log(self, *a, **k):
            pass
    wandb = _WandbStub()

from torch.utils.tensorboard import SummaryWriter

import mogen.utils.misc as misc
import mogen.utils.lr_sched as lr_sched
from mogen.utils.misc import NativeScalerWithGradNormCount as NativeScaler


def is_main():
    return (not dist.is_available() or not dist.is_initialized()
            or dist.get_rank() == 0)


def def_value():
    return 0.0


def lengths_to_mask(lengths, device, max_len) -> torch.Tensor:
    lengths = torch.tensor(lengths, device=device)
    max_len = max_len if max_len else max(lengths)
    mask = torch.arange(max_len, device=device).expand(
        len(lengths), max_len) < lengths.unsqueeze(1)
    return mask


class MoLingoTrainer:
    def __init__(self, args, model, model_without_ddp, vae_model, datamodule, rank=0, ae=False):
        self.opt = args
        self.model = model
        self.ae = ae
        self.model_without_ddp = model_without_ddp
        self.vae_model = vae_model
        self.device = args.device
        self.datamodule = datamodule
        self.distributed = args.distributed
        if self.vae_model is not None:
            self.vae_model.eval()
        self.rank = rank

        if rank == 0:
            wandb.init(
                project='molingo-ms',
                name=self.opt.name,
            )
            self.writer = SummaryWriter(log_dir=self.opt.log_dir)
        else:
            self.writer = None

    def forward(self, batch_data, plot_t2m, std_factor):
        # cached-latent path: batch = (caption, mu, std, m_lens, names); z = mu + std*eps
        conds, mu, std, m_lens, _names = batch_data
        mu = mu.detach().float().to(self.device)
        std = std.detach().float().to(self.device)
        x = (mu + std * torch.randn_like(std)).mul_(std_factor)

        with torch.cuda.amp.autocast():
            loss, loss_dict = self.model(x, conds, m_lens)

        return loss, loss_dict

    @torch.no_grad()
    def _val_flow_loss(self, val_loader):
        self.model.eval()
        tot, n = 0.0, 0
        for batch in val_loader:
            loss, _ = self.forward(batch, None, std_factor=self.opt.std_factor)
            tot += float(loss.item()); n += 1
        self.model.train()
        return tot / max(n, 1)

    def train(self, train_loader, eval_val_loader, motionencoder, textencoder, plot_eval):
        self.model.to(self.device)
        if self.vae_model is not None:
            self.vae_model.to(self.device)

        model_without_ddp = self.model_without_ddp
        loss_scaler = NativeScaler()
        base_lr = self.opt.base_lr

        param_groups = misc.add_weight_decay(model_without_ddp, 0.02)
        self.optimizer = torch.optim.AdamW(param_groups, lr=base_lr, betas=(0.9, 0.95))

        # weight_decay=0.02 is an order of magnitude too weak to contain the
        # runaway growth of the seqTransDecoder LayerNorm gains: over four epochs
        # decay pulls them back only ~1.3%, while unconstrained they grow ~24% over
        # the same span. These 48 parameters are therefore hard-clamped to [-2, 2]
        # after every accepted step -- close to twice their healthy observed range
        # (min ~0.34 / max ~1.17), loose enough not to disturb normal learning but
        # tight enough that they cannot diverge.
        NORM_GAIN_CLAMP = (-2.0, 2.0)
        norm_gain_params = [
            p for name, p in model_without_ddp.named_parameters()
            if name.startswith('seqTransDecoder.layers.') and '.norm' in name and name.endswith('.weight')
        ]
        print(f"[norm-gain-clamp] tracking {len(norm_gain_params)} seqTransDecoder LayerNorm gain "
              f"parameters, clamped to {NORM_GAIN_CLAMP} after every accepted step")

        epoch = 0
        it = 0

        resume_path = pjoin(self.opt.model_dir, "latest.pth")  # continue across SLURM wall-time
        if os.path.exists(resume_path):
            torch.cuda.empty_cache()
            checkpoint = torch.load(resume_path, map_location='cpu')
            print(f"Loading from resume path {resume_path}")
            model_without_ddp.load_state_dict(checkpoint['model'], strict=False)  # T5 stripped from ckpt
            model_params = list(model_without_ddp.parameters())
            ema_state_dict = checkpoint['model_ema']
            # model_ema has t5_model.* stripped (frozen, not tracked in EMA).
            # Fall back to current model param for any missing key (frozen T5 layers).
            ema_params = [
                ema_state_dict[name].cuda() if name in ema_state_dict
                else param.data.clone().cuda()
                for name, param in model_without_ddp.named_parameters()
            ]
            # Restore optimizer state (AdamW m/v moments) and AMP scaler.
            if 'optimizer' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer'])
                print(f"Restored optimizer state from checkpoint")
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])
                print(f"Restored loss_scaler state from checkpoint")
            epoch = int(checkpoint.get('epoch', -1)) + 1  # resume from next epoch
            print(f"Resume checkpoint {resume_path}, resuming from epoch {epoch}")
            # best_val has to be restored from the checkpoint. Otherwise every
            # resume resets it to inf, so the first eval after resuming counts as a
            # "new best" no matter how much worse it is and unconditionally
            # overwrites best.pth -- a val of 1.499 at epoch 140 replaced the true
            # best of 1.047 at epoch 120 this way, irrecoverably.
            resumed_best_val = checkpoint.get('best_val')
            self.best_val = float(resumed_best_val) if resumed_best_val is not None else float('inf')
            print(f"Resumed best_val = {self.best_val}")
            torch.cuda.empty_cache()
            del checkpoint
        else:
            model_params = list(model_without_ddp.parameters())
            ema_params = copy.deepcopy(model_params)
            print("Training from scratch")
            self.best_val = float('inf')

        total_iters = self.opt.max_epoch * len(train_loader)
        print(f'Total Epochs: {self.opt.max_epoch}, Total Iters: {total_iters}')
        print('Iters Per Epoch, Training: %04d, Validation: %03d' % (len(train_loader), len(eval_val_loader)))

        # Loss-spike guard: besides non-finite values, catch losses that have not
        # blown up yet but are already clearly abnormal, so their backward pass
        # cannot push the optimizer somewhere it cannot recover from. The observed
        # failure mode is a loss that jumps 2-3x within an epoch and stays there,
        # reaching NaN only one or two epochs later; skipping the backward pass on
        # the first spiking batch avoids entering that irreversible region at all.
        LOSS_SPIKE_WINDOW = 100     # rolling window size (baseline of recent healthy loss)
        LOSS_SPIKE_MULT = 1.5      # a loss above this multiple of the window median is abnormal
        # Threshold rationale, from replaying two real divergences in a unit test:
        # one spiked to 2.66x the baseline, the other to 1.51x (an epoch-aggregated
        # figure, so the true per-step spike was likely higher). 1.5x covers both
        # without firing on the +-15% noise of normal batches. It is not provable
        # that this catches every gradual spike at its first bad batch -- no
        # per-batch history exists -- but both known divergences took one to two
        # epochs to reach NaN, so even if the earliest batches slip through, the
        # more severe ones that follow are very likely to be caught.
        LOSS_SPIKE_WARMUP = 50     # no spike judgement until the window holds this many healthy samples
        loss_history = deque(maxlen=LOSS_SPIKE_WINDOW)

        # Grad-norm guard: the loss check only catches batches whose forward pass
        # already looks wrong. A recovered optimizer state showed exp_avg and
        # exp_avg_sq NaN across 443 parameters, meaning batches with a
        # normal-looking forward loss but an already-abnormal backward gradient had
        # slipped through, and their applied updates poisoned AdamW's momentum,
        # after which the corruption spread irreversibly to every parameter.
        # The raw pre-clip norm from clip_grad_norm_ is an earlier and more direct
        # signal: it intercepts before optimizer.step(), whereas the loss guard can
        # only notice on the next forward pass, by which point it is too late.
        # Under DDP the gradient all_reduce happens inside backward(), so gradients
        # are already synchronized on return and this norm is naturally identical
        # across ranks; no extra all_reduce is needed to agree on the skip.
        GRAD_NORM_SPIKE_WINDOW = 100
        GRAD_NORM_SPIKE_MULT = 3.0   # unlike the loss threshold, this one was never
                                      # back-tested against recorded gradient-norm
                                      # history; it is set deliberately looser than the
                                      # loss threshold and may need adjusting after
                                      # observing a real run.
        GRAD_NORM_SPIKE_WARMUP = 50
        grad_norm_history = deque(maxlen=GRAD_NORM_SPIKE_WINDOW)

        # First-trouble snapshot: the skip rate is tallied per epoch, and once it
        # clearly exceeds background noise (observed noise is 0-4 skips out of the
        # ~554 steps in an epoch, i.e. <1%; a genuinely diverging epoch reached
        # 196/554 ~= 35%) the run has entered irreversible sustained divergence, so
        # one standalone snapshot is written (once only, never overwritten). That
        # makes the moment trouble started directly reproducible without retraining
        # from best every time.
        DIVERGENCE_SKIP_RATE_THRESHOLD = 0.05  # 5%, far above the observed <1% background noise
        divergence_ckpt_path = pjoin(self.opt.model_dir, "first_divergence.pth")

        # Runaway-skip circuit breaker: loss_history and grad_norm_history are only
        # appended on accepted steps, so once the model state has genuinely drifted
        # the baseline can never catch up with the current loss level and the run
        # self-locks: every step is judged abnormal, the baseline never updates, and
        # so the next step is judged abnormal too. One real run entered this loop
        # around epoch 130 and stayed at a 100% skip rate for the next 530 epochs
        # without a single genuine parameter update -- pure wasted compute that no
        # existing mechanism would have surfaced.
        # The breaker: when consecutive skips exceed a threshold (far above
        # background noise, and clearly shorter than one epoch's step count) the
        # baseline is treated as stale, the history is cleared, and the next step is
        # forced through. Non-finite (NaN/Inf) batches are never force-accepted:
        # those genuinely corrupt the model, and the breaker exists only to undo a
        # stale baseline, not to override a value that is bad in itself.
        RUNAWAY_SKIP_THRESHOLD = 200
        consecutive_skip = 0

        # ===== Diagnostic instrumentation =====
        # Replaces coarse logging that only fired when a guard tripped with per-step
        # recording, so the gradual run-up to a divergence (gradient and momentum
        # trends, mask sampling distribution) is visible in full rather than only its
        # outcome. Written on the main rank only, so DDP synchronization is unaffected.
        DIAG_OPT_STATS_INTERVAL = 10   # sample AdamW state every N accepted steps (bounds the overhead)
        DIAG_CKPT_EPOCH_INTERVAL = 5   # regular snapshot interval, in epochs
        DIAG_WATCH_SKIP_RATE = 0.01    # an epoch above this skip rate gets an extra snapshot; far below the
                                       # 5% divergence threshold, so the onset is archived before it qualifies
        diag_trace_path = pjoin(self.opt.meta_dir, "diag_trace.jsonl")
        diag_snapshot_dir = pjoin(self.opt.model_dir, "diag_snapshots")
        diag_trace_f = None
        if is_main():
            os.makedirs(diag_snapshot_dir, exist_ok=True)
            diag_trace_f = open(diag_trace_path, "a")  # held open; reopening every step would cost more
        diag_accepted_counter = 0

        def _diag_write(rec):
            if diag_trace_f is not None:
                diag_trace_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                diag_trace_f.flush()  # flush per step so a kill or crash cannot lose the last records

        while epoch < self.opt.max_epoch:
            if self.opt.distributed:
                train_loader.sampler.set_epoch(epoch)
            self.model.train()
            torch.backends.cudnn.deterministic = False
            if self.vae_model is not None:
                self.vae_model.eval()

            metric_logger = misc.MetricLogger(delimiter="  ")
            metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))

            self.optimizer.zero_grad()

            loss_value = 0.0
            epoch_skip_count = 0
            epoch_total_steps = 0
            for i, batch in enumerate(train_loader):
                it += 1
                epoch_total_steps += 1
                lr_sched.adjust_learning_rate(self.optimizer, i / len(train_loader) + epoch, base_lr, self.opt)

                loss, loss_dict = self.forward(batch, plot_eval, std_factor=self.opt.std_factor)
                loss_value = loss.item()
                # The diagnostic fields are computed in forward() before any skip
                # decision and shared by all three branches (loss-skip, grad-skip,
                # accepted), so the mask and timestep statistics recorded for one step
                # cannot differ depending on which branch it took.
                diag_fields = {k: v for k, v in loss_dict.items() if k.startswith('diag_')}

                # Local abnormality test: non-finite, or a clear spike away from the recent healthy level.
                is_nonfinite = not math.isfinite(loss_value)
                is_spike = False
                spike_baseline = None
                if not is_nonfinite and len(loss_history) >= LOSS_SPIKE_WARMUP:
                    spike_baseline = statistics.median(loss_history)
                    is_spike = loss_value > spike_baseline * LOSS_SPIKE_MULT
                local_bad = is_nonfinite or is_spike

                # DDP-safe decision: every rank must agree on whether to skip. The
                # backward() inside loss_scaler is the DDP gradient all_reduce
                # synchronization point, so if only some ranks skip it the remaining
                # ranks deadlock at the all_reduce and the job dies with
                # ChildFailedError -- the mechanism behind one of the observed crashes.
                if self.opt.distributed:
                    flags = torch.tensor(
                        [1.0 if local_bad else 0.0, 1.0 if is_nonfinite else 0.0],
                        device=self.device)
                    dist.all_reduce(flags, op=dist.ReduceOp.MAX)
                    skip_batch = flags[0].item() > 0.5
                    any_nonfinite = flags[1].item() > 0.5
                else:
                    skip_batch = local_bad
                    any_nonfinite = is_nonfinite

                # Note the deliberate absence of an "else: consecutive_skip = 0" here.
                # Updating the counter only during the loss check left a hole in the
                # breaker: passing the loss check (skip_batch=False) reset the counter,
                # so a grad-norm check that kept rejecting step after step was never
                # counted and could never trip the breaker -- a second route into the
                # same self-locking baseline loop. It was reproduced by a run in which
                # the loss passed on every step while the grad norm was continuously
                # rejected, idling exactly as the 530-epoch case did. The counter now
                # increments only on skip, and resets only when a step passes both
                # checks or when the breaker fires (handled symmetrically at the
                # grad-norm check below).
                if skip_batch:
                    consecutive_skip += 1
                # The breaker only undoes persistent misjudgement caused by a stale
                # baseline. If any rank reports non-finite, force-accept is never
                # allowed: that is not a baseline problem, the step itself is bad.
                force_accept = skip_batch and (consecutive_skip >= RUNAWAY_SKIP_THRESHOLD) and not any_nonfinite

                if skip_batch and not force_accept:
                    reason = "non-finite" if is_nonfinite else (
                        f"spike (>{LOSS_SPIKE_MULT}x baseline={spike_baseline:.4f})" if is_spike
                        else "flagged by another rank")
                    if is_main():
                        print(f"[WARN] bad loss ({loss_value}) at epoch {epoch} step {i} "
                              f"[{reason}], skipping batch on all ranks")
                    # Record the contents of the batch that actually tripped on this
                    # rank (caption, length, event key) to see whether the same samples
                    # are always responsible. Each detecting rank logs its own, because
                    # when a step is flagged by another rank this rank's batch was in
                    # fact normal.
                    if local_bad:
                        batch_conds, _, _, batch_m_lens, batch_names = batch
                        rank = dist.get_rank() if self.opt.distributed else 0
                        record = {
                            "epoch": epoch, "step": i, "rank": rank,
                            "loss_value": loss_value, "reason": reason,
                            "names": list(batch_names),
                            "captions": list(batch_conds),
                            "m_lens": [int(x) for x in batch_m_lens],
                        }
                        anomaly_log = pjoin(self.opt.meta_dir, "anomaly_batches.jsonl")
                        with open(anomaly_log, "a") as f:
                            f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    epoch_skip_count += 1
                    self.optimizer.zero_grad()
                    if is_main():
                        _diag_write({"epoch": epoch, "step": i, "it": it, "outcome": "loss_skip",
                                     "loss": loss_value, "reason": reason, **diag_fields})
                    # A skipped batch never calls backward(), so PyTorch does not
                    # release this iteration's forward graph (its activations). Without
                    # an explicit del it stays alive until the next forward() finishes
                    # and rebinds the reference -- at that moment two complete graphs are
                    # held at once and peak memory doubles. That, rather than any
                    # overhead of the detection itself, is why both observed OOMs
                    # occurred immediately after a skip.
                    del loss, loss_dict
                    continue

                if force_accept:
                    if is_main():
                        print(f"[WARN] runaway skip streak ({consecutive_skip} consecutive) at "
                              f"epoch {epoch} step {i} — baseline presumed stale, clearing "
                              f"loss/grad-norm history and forcing this step to be accepted "
                              f"so training can resume")
                    loss_history.clear()
                    grad_norm_history.clear()
                    consecutive_skip = 0
                    # Deliberately no continue: let this step fall through and complete the accept path.

                loss_history.append(loss_value)

                grad_norm_threshold = (
                    statistics.median(grad_norm_history) * GRAD_NORM_SPIKE_MULT
                    if len(grad_norm_history) >= GRAD_NORM_SPIKE_WARMUP else None)
                grad_norm, grad_skipped = loss_scaler(
                    loss, self.optimizer, clip_grad=3.0, parameters=self.model.parameters(),
                    update_grad=True, skip_step_if_norm_gt=grad_norm_threshold)
                self.optimizer.zero_grad()

                if grad_skipped:
                    epoch_skip_count += 1
                    norm_val = float(grad_norm) if torch.isfinite(grad_norm) else float('nan')
                    consecutive_skip += 1
                    grad_is_nonfinite = not math.isfinite(norm_val)
                    grad_runaway = (consecutive_skip >= RUNAWAY_SKIP_THRESHOLD) and not grad_is_nonfinite
                    if grad_runaway:
                        if is_main():
                            print(f"[WARN] runaway grad-skip streak ({consecutive_skip} consecutive) at "
                                  f"epoch {epoch} step {i} — grad-norm baseline presumed stale, clearing "
                                  f"loss/grad-norm history so upcoming steps get judged against a fresh "
                                  f"baseline (this step itself is still skipped, reset takes effect next step)")
                        loss_history.clear()
                        grad_norm_history.clear()
                        consecutive_skip = 0
                    if is_main():
                        print(f"[WARN] bad grad_norm ({norm_val:.4f}) at epoch {epoch} step {i} "
                              f"[grad-spike, threshold={grad_norm_threshold}], step skipped")
                    batch_conds, _, _, batch_m_lens, batch_names = batch
                    rank = dist.get_rank() if self.opt.distributed else 0
                    record = {
                        "epoch": epoch, "step": i, "rank": rank,
                        "grad_norm": norm_val, "reason": "grad-spike",
                        "names": list(batch_names),
                        "captions": list(batch_conds),
                        "m_lens": [int(x) for x in batch_m_lens],
                    }
                    anomaly_log = pjoin(self.opt.meta_dir, "anomaly_batches.jsonl")
                    with open(anomaly_log, "a") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if is_main():
                        _diag_write({"epoch": epoch, "step": i, "it": it, "outcome": "grad_skip",
                                     "loss": loss_value, "grad_norm": norm_val,
                                     "grad_norm_threshold": grad_norm_threshold, **diag_fields})
                    del loss, loss_dict
                    continue

                # Only a step that passed both the loss and grad-norm checks resets the consecutive-skip counter.
                consecutive_skip = 0

                if torch.isfinite(grad_norm):
                    grad_norm_history.append(float(grad_norm))

                with torch.no_grad():
                    for p in norm_gain_params:
                        p.clamp_(*NORM_GAIN_CLAMP)

                torch.cuda.synchronize()

                update_ema(ema_params, model_params, rate=0.9999)

                metric_logger.update(loss=loss_value)
                lr = self.optimizer.param_groups[0]["lr"]
                metric_logger.update(lr=lr)

                if is_main():
                    diag_accepted_counter += 1
                    rec = {"epoch": epoch, "step": i, "it": it, "outcome": "accepted",
                           "loss": loss_value, "grad_norm": float(grad_norm), "lr": lr,
                           "grad_norm_threshold": grad_norm_threshold, **diag_fields}
                    if diag_accepted_counter % DIAG_OPT_STATS_INTERVAL == 0:
                        opt_v, opt_m, opt_eff = _adamw_diag_stats(self.optimizer)
                        rec.update({"opt_max_exp_avg_sq": opt_v, "opt_max_exp_avg": opt_m,
                                    "opt_max_eff_step": opt_eff})
                    _diag_write(rec)

            if is_main():
                wandb.log({"train/loss": loss_value}, step=epoch)
                if self.writer:
                    self.writer.add_scalar('train/loss', loss_value, epoch)

            metric_logger.synchronize_between_processes()
            print(f'epoch {epoch}  Averaged stats: {metric_logger}')

            # First-trouble snapshot: an epoch whose skip rate clearly exceeds
            # background noise has entered sustained divergence, so one standalone
            # snapshot is kept (first occurrence only, never overwritten) to make the
            # onset directly reproducible without retraining from best.
            epoch_skip_rate = (epoch_skip_count / epoch_total_steps) if epoch_total_steps > 0 else 0.0
            if (is_main() and epoch_skip_rate > DIVERGENCE_SKIP_RATE_THRESHOLD
                    and not os.path.exists(divergence_ckpt_path)):
                print(f'[divergence] epoch {epoch} skip_rate={epoch_skip_rate:.3f} '
                      f'({epoch_skip_count}/{epoch_total_steps}) exceeds threshold {DIVERGENCE_SKIP_RATE_THRESHOLD}; '
                      f'saving first-trouble snapshot -> {divergence_ckpt_path}')
                misc.save_model(self.opt.model_dir, model_without_ddp=model_without_ddp, optimizer=self.optimizer,
                                loss_scaler=loss_scaler, epoch=epoch, ema_params=ema_params,
                                epoch_name="first_divergence", best_val=self.best_val)

            # Diagnostic snapshots: one at a regular interval, plus an extra one
            # whenever the skip rate crosses an early-warning line set far below the
            # divergence criterion. The point is to archive the complete optimizer
            # state (exp_avg / exp_avg_sq) both just before and just after a
            # divergence, rather than waiting for the 5% criterion to fire, by which
            # time several epochs may already have passed. These go to a separate
            # subdirectory and are never overwritten, so resume logic (which only looks
            # at latest.pth under model_dir) is unaffected.
            if is_main():
                is_periodic = (epoch % DIAG_CKPT_EPOCH_INTERVAL == 0)
                is_watch = epoch_skip_rate > DIAG_WATCH_SKIP_RATE
                if is_periodic or is_watch:
                    snap_reason = "+".join(filter(None, [is_periodic and "periodic", is_watch and "watch"]))
                    print(f'[diag-snapshot] epoch {epoch} skip_rate={epoch_skip_rate:.3f} reason={snap_reason}')
                    misc.save_model(diag_snapshot_dir, model_without_ddp=model_without_ddp,
                                    optimizer=self.optimizer, loss_scaler=loss_scaler, epoch=epoch,
                                    ema_params=ema_params, epoch_name=f"diag_ep{epoch:04d}",
                                    best_val=self.best_val)

            epoch += 1

            # 272-TMR eval bypassed (different repr); use val flow-loss proxy and
            # save checkpoints periodically; final selection is post-hoc via judge.
            # Save latest every 10 epochs so a NaN cannot cost too much progress.
            if is_main() and epoch % 10 == 0:
                misc.save_model(self.opt.model_dir, model_without_ddp=model_without_ddp, optimizer=self.optimizer,
                                loss_scaler=loss_scaler, epoch=epoch, ema_params=ema_params, epoch_name="latest",
                                best_val=self.best_val)
            if epoch % self.opt.eval_every_e == 0:
                val_loss = self._val_flow_loss(eval_val_loader)
                if is_main():
                    wandb.log({"val/flow_loss": val_loss}, step=epoch)
                    if self.writer:
                        self.writer.add_scalar('val/flow_loss', val_loss, epoch)
                    print(f'  [val] epoch {epoch} flow_loss {val_loss:.5f} (best {self.best_val:.5f})')
                    # always overwrite latest (full ckpt for resume)
                    misc.save_model(self.opt.model_dir, model_without_ddp=model_without_ddp, optimizer=self.optimizer,
                                    loss_scaler=loss_scaler, epoch=epoch, ema_params=ema_params, epoch_name="latest",
                                    best_val=self.best_val)
                    if val_loss < self.best_val:
                        self.best_val = val_loss
                        # best: ema-only, no optimizer (saves ~3GB vs full ckpt)
                        misc.save_model_simplified(self.opt.model_dir, epoch=epoch,
                                                   model_without_ddp=model_without_ddp,
                                                   ema_params=ema_params, epoch_name="best")


def update_ema(target_params, source_params, rate=0.99):
    """Update target parameters to be closer to source parameters via EMA."""
    for targ, src in zip(target_params, source_params):
        targ.detach().mul_(rate).add_(src, alpha=1 - rate)


@torch.no_grad()
def _adamw_diag_stats(optimizer):
    """Sample the extremes of AdamW's second moment, momentum, and effective step size.

    Diagnostic only. It tests the hypothesis that AdamW state accumulates abnormally
    during a loss plateau and is then detonated by one slightly larger gradient.
    Called on sampled steps rather than every step so the O(#params) cost does not
    slow training. Extremes are accumulated on the GPU with torch.maximum and
    synchronized with just three .item() calls at the end; calling .item() per
    parameter would mean 444*3 host-device synchronizations.
    """
    max_v = max_m = max_eff = None
    for group in optimizer.param_groups:
        lr = group['lr']
        eps = group.get('eps', 1e-8)
        for p in group['params']:
            state = optimizer.state.get(p)
            if not state or 'exp_avg_sq' not in state:
                continue
            v, m = state['exp_avg_sq'], state['exp_avg']
            v_max, m_max = v.abs().max(), m.abs().max()
            eff_max = (lr * m / (v.sqrt() + eps)).abs().max()
            max_v = v_max if max_v is None else torch.maximum(max_v, v_max)
            max_m = m_max if max_m is None else torch.maximum(max_m, m_max)
            max_eff = eff_max if max_eff is None else torch.maximum(max_eff, eff_max)
    return (max_v.item() if max_v is not None else 0.0,
            max_m.item() if max_m is not None else 0.0,
            max_eff.item() if max_eff is not None else 0.0)
