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

        # 2026-07-24第二版修复：weight_decay=0.02对seqTransDecoder的LayerNorm gain
        # 这个具体的失控增长来说力度差了一个数量级(实测4个epoch里衰减只能拉回
        # ~1.3%,而无约束时同样4个epoch能涨~24%)，光靠decay压不住。改成硬性clamp
        # 作为保底：每个accepted step之后，把这48个参数直接夹到[-2,2]区间——是
        # 历史健康范围(ep105-115实测min~0.34/max~1.17)的接近2倍，足够宽松不影响
        # 正常学习，但能确保它不可能真正跑飞。
        NORM_GAIN_CLAMP = (-2.0, 2.0)
        norm_gain_params = [
            p for name, p in model_without_ddp.named_parameters()
            if name.startswith('seqTransDecoder.layers.') and '.norm' in name and name.endswith('.weight')
        ]
        print(f"[norm-gain-clamp] 已锁定{len(norm_gain_params)}个seqTransDecoder LayerNorm gain参数，"
              f"每步accepted之后clamp到{NORM_GAIN_CLAMP}")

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
            # best_val 必须随 checkpoint 恢复，否则每次续训都会重置为 inf，
            # 导致续训后第一次 eval（哪怕比历史最优差很多）也会被当作"新的最优"
            # 无条件覆盖 best.pth（4244791 ep140 val=1.499 就这样覆盖掉了
            # ep120 val=1.047 的真实最优模型，且不可恢复）。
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

        # Loss-spike guard: 除了 non-finite，还要拦截"未爆炸但已明显异常"的 loss，
        # 防止其反传把优化器推入无法恢复的区域。历史上多次崩溃都表现为：某个
        # epoch 内 loss 先跳升 2-3x 且不回落，持续 1-2 个 epoch 后才最终 NaN
        # （4202785 ep90→92, 4239640/4244791 ep122/126附近），若能在跳升的
        # 第一个 batch 就跳过反传，就不会把模型推向那个不可逆区域。
        LOSS_SPIKE_WINDOW = 100     # 滚动窗口大小（近期正常 loss 的基线）
        LOSS_SPIKE_MULT = 1.5      # 超过基线中位数的这个倍数即判定异常
        # 阈值选择依据(单测复刻两次真实崩溃): 4202785 ep90 spike 2.66x 基线,
        # 4239640 ep122 spike 1.51x 基线(epoch聚合值,单步真实spike可能更高)。
        # 1.5x 能覆盖两者且对 ±15% 量级的正常batch噪声无误触发；但由于没有
        # 逐batch粒度的历史数据,无法证明对所有渐进式spike都能在"第一个坏batch"
        # 就拦下——已知的两次崩溃都是spike后持续1-2个epoch才到NaN,即使漏过
        # 最早的1-2个batch,后续更严重的batch大概率会被拦截。
        LOSS_SPIKE_WARMUP = 50     # 窗口积累到这么多个正常样本前不做异常判定
        loss_history = deque(maxlen=LOSS_SPIKE_WINDOW)

        # Grad-norm guard：loss值检测只能拦截"前向就已经看得出异常"的batch，但
        # latest.pth(ep120)的optimizer state显示443个参数的exp_avg/exp_avg_sq
        # 全部NaN——说明存在"前向loss看起来正常、但反传梯度已经异常"的漏网batch，
        # 被正常应用的update污染了AdamW的动量，此后不可逆扩散到全部参数。
        # clip_grad_norm_ 裁剪前的原始范数是更早、更直接的信号：在 optimizer.step()
        # 之前拦截，此前的loss-guard只能在下一步的forward才发现"已经晚了"。
        # DDP下 backward() 内部完成梯度all_reduce，返回后各rank梯度已同步，
        # 故此处的norm在各rank间天然一致，不需要额外all_reduce同步skip决策。
        GRAD_NORM_SPIKE_WINDOW = 100
        GRAD_NORM_SPIKE_MULT = 3.0   # 阈值未经真实梯度范数历史数据验证(不同于loss阈值
                                      # 曾用历史崩溃数据回测)，暂按比loss更宽松的倍数设置，
                                      # 需要实际跑一段观察是否合理，必要时调整。
        GRAD_NORM_SPIKE_WARMUP = 50
        grad_norm_history = deque(maxlen=GRAD_NORM_SPIKE_WINDOW)

        # "首次问题快照"：每个epoch统计skip率，一旦明显超出背景噪音水平
        # (历史观察:正常噪音0-4次/epoch，约554步/epoch即<1%；真正开始发散时
        # 196/554≈35%)，说明进入了不可逆的持续发散区间，保存一份独立快照
        # (仅保存一次，不覆盖)，方便直接从"刚开始出问题"这个点复现/排查，
        # 而不必每次都从best重新训练一遍到出问题为止。
        DIVERGENCE_SKIP_RATE_THRESHOLD = 0.05  # 5%，远高于观察到的<1%背景噪音
        divergence_ckpt_path = pjoin(self.opt.model_dir, "first_divergence.pth")

        # Runaway-skip 熔断（2026-07-22新增）：loss_history/grad_norm_history 只在
        # 被接受的step才append——一旦模型状态真的偏离，导致基线永远追不上当前的
        # loss水平，就会陷入"每一步都被判定异常->基线永不更新->下一步还是被判定
        # 异常"的自锁死循环。molingo_event_large_vae_custom138_136d 的真实训练在
        # ep130左右进入这个循环后，直到ep660(强制超过530个epoch)skip率都是100%，
        # 一次真正的参数更新都没发生过，纯粹浪费算力且不会被现有机制发现。
        # 熔断：连续skip超过阈值(远高于background noise，也明显短于1个epoch的
        # 步数)时，判定基线已经失真，清空历史强制下一步被接受(let it reset)。
        # 但非有限(NaN/Inf)的batch任何时候都不允许强制接受——那是真正会腐蚀模型
        # 的情况，熔断只处理"基线过期导致的误判"，不能绕过"值本身就是坏的"。
        RUNAWAY_SKIP_THRESHOLD = 200
        consecutive_skip = 0

        # ===== 诊断专用instrumentation（2026-07-23，event崩溃根因排查第一步）=====
        # 目的：把guard触发时才记录的粗粒度日志，换成逐步记录，这样崩溃前的
        # 渐变过程(梯度/动量趋势、mask采样分布)能被完整看到，而不是只看到
        # "guard判定异常"这个结果。全程只在主rank写，不影响DDP同步逻辑。
        DIAG_OPT_STATS_INTERVAL = 10   # 每隔多少个accepted step采样一次AdamW状态(控制开销)
        DIAG_CKPT_EPOCH_INTERVAL = 5   # 常规快照间隔(epoch)
        DIAG_WATCH_SKIP_RATE = 0.01    # 该epoch skip率超过此值时额外存一份快照(远低于5%的divergence阈值，
                                       # 目的是在"刚开始出问题"但还没到divergence判定标准前就留档)
        diag_trace_path = pjoin(self.opt.meta_dir, "diag_trace.jsonl")
        diag_snapshot_dir = pjoin(self.opt.model_dir, "diag_snapshots")
        diag_trace_f = None
        if is_main():
            os.makedirs(diag_snapshot_dir, exist_ok=True)
            diag_trace_f = open(diag_trace_path, "a")  # 持久打开，避免每步重新open的开销
        diag_accepted_counter = 0

        def _diag_write(rec):
            if diag_trace_f is not None:
                diag_trace_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                diag_trace_f.flush()  # 逐步flush：一旦被kill/崩溃也不丢最后几条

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
                # 诊断字段在skip判定之前就已经算好(molingo.py forward()里加的)，
                # 三个分支(loss-skip/grad-skip/accepted)共用，保证同一份数据不会因为
                # 走了哪条分支而记录不一致的mask/时间步统计。
                diag_fields = {k: v for k, v in loss_dict.items() if k.startswith('diag_')}

                # 本地异常判定：non-finite，或明显偏离近期正常水平(spike)。
                is_nonfinite = not math.isfinite(loss_value)
                is_spike = False
                spike_baseline = None
                if not is_nonfinite and len(loss_history) >= LOSS_SPIKE_WARMUP:
                    spike_baseline = statistics.median(loss_history)
                    is_spike = loss_value > spike_baseline * LOSS_SPIKE_MULT
                local_bad = is_nonfinite or is_spike

                # DDP-safe 判定：必须所有 rank 一致决定是否跳过。loss_scaler 内部
                # 的 backward() 是 DDP 梯度 all_reduce 同步点，若只有部分 rank
                # continue 跳过 backward，其余 rank 会在 all_reduce 处死锁
                # → ChildFailedError（这正是 4239640 ep125 崩溃的机制）。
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

                # 注意：这里不再有"else: consecutive_skip = 0"——2026-07-25发现并修复
                # 一个熔断覆盖漏洞：consecutive_skip 原来只在loss判定阶段更新，loss判定
                # 通过(skip_batch=False)就会把计数器清零，哪怕紧接着的grad-norm判定持续
                # 判定异常，也完全不会被计入、更不会触发熔断——这就是"guard基线自锁死循环"
                # 那类bug没被堵死的另一条路径（真实复现：event_lnfix从头训练ep114-115，
                # loss每步都判定正常但grad-norm持续被拦，跟历史540epoch空转同一类问题）。
                # 现在改成：只在skip_batch时递增，只在"这一步真正完整通过两道检查"或
                # 触发熔断时才清零(下方grad-norm判定处对称处理)。
                if skip_batch:
                    consecutive_skip += 1
                # 熔断只处理"基线过期导致的持续误判"，任何rank报告non-finite时
                # 一律不允许强制接受——那种情况不是基线的问题，是这一步本身就坏。
                force_accept = skip_batch and (consecutive_skip >= RUNAWAY_SKIP_THRESHOLD) and not any_nonfinite

                if skip_batch and not force_accept:
                    reason = "non-finite" if is_nonfinite else (
                        f"spike (>{LOSS_SPIKE_MULT}x baseline={spike_baseline:.4f})" if is_spike
                        else "flagged by another rank")
                    if is_main():
                        print(f"[WARN] bad loss ({loss_value}) at epoch {epoch} step {i} "
                              f"[{reason}], skipping batch on all ranks")
                    # 记录本rank实际触发异常的那个batch的内容(caption/长度/event key)，
                    # 用于排查是否总是固定内容触发(每个检测到异常的rank各自记一份，
                    # 因为"flagged by another rank"时本rank自己的batch其实是正常的)。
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
                    # 跳过的batch从没调用backward()，PyTorch不会自动释放这轮的前向
                    # 计算图(激活值)；若不显式del，它会一直挂到下一轮forward()执行完
                    # 才被替换引用——那一刻等于同时持有两轮完整图，峰值显存翻倍。
                    # 这正是两次OOM(4244791 ep146 / 4620833 ep49)都紧跟在skip之后
                    # 发生的真实原因，而不是检测机制本身的开销。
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
                    # 不 continue：让这一步照常往下走完成accept流程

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

                # 这一步完整通过了loss和grad-norm两道检查，才真正清零连续skip计数。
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

            # 首次问题快照：这个epoch的skip率若明显超出背景噪音，说明进入了
            # 持续发散区间，存一份独立快照(只存第一次，不覆盖)，之后可以直接
            # 从这个"刚开始出问题"的点复现/排查，不必每次都从best重训到出问题为止。
            epoch_skip_rate = (epoch_skip_count / epoch_total_steps) if epoch_total_steps > 0 else 0.0
            if (is_main() and epoch_skip_rate > DIVERGENCE_SKIP_RATE_THRESHOLD
                    and not os.path.exists(divergence_ckpt_path)):
                print(f'[divergence] epoch {epoch} skip_rate={epoch_skip_rate:.3f} '
                      f'({epoch_skip_count}/{epoch_total_steps}) 超过阈值{DIVERGENCE_SKIP_RATE_THRESHOLD}，'
                      f'保存首次问题快照 -> {divergence_ckpt_path}')
                misc.save_model(self.opt.model_dir, model_without_ddp=model_without_ddp, optimizer=self.optimizer,
                                loss_scaler=loss_scaler, epoch=epoch, ema_params=ema_params,
                                epoch_name="first_divergence", best_val=self.best_val)

            # 诊断快照（2026-07-23）：常规间隔存一份 + skip率一旦超过一个远低于
            # divergence判定标准的"预警线"就额外多存一份——目的是把"崩溃前一刻"
            # 和"崩溃后"两个状态的完整optimizer state(exp_avg/exp_avg_sq)都留档，
            # 不用等真正divergence判定(5%)触发才存，那时可能已经晚了几个epoch。
            # 存到独立子目录、不覆盖，不影响resume逻辑(只认model_dir下的latest.pth)。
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
            # 每10个epoch保存一次 latest，防止 NaN 丢失过多进度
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
    """采样AdamW二阶矩/动量/有效步长的极值（2026-07-23诊断专用）。
    用于验证"loss平台期AdamW状态异常累积、被某一步稍大梯度引爆"这个假设。
    只在被主动采样的step调用（不是每步都调），避免O(#params)开销拖慢训练。
    极值在GPU上用torch.maximum累积，只在最后做3次.item()同步，避免对
    444个参数逐个.item()造成444*3次host-device同步拖慢训练。"""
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
