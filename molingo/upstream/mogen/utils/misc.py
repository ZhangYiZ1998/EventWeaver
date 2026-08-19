import builtins
import copy
import datetime
import os
import time
from collections import defaultdict, deque
from pathlib import Path

import torch
import torch.distributed as dist
from torch import inf


class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a
    window or the global series average.
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        if not is_dist_avail_and_initialized():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        dist.barrier()
        dist.all_reduce(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        if not self.deque:
            return float('nan')
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        if not self.deque:
            return float('nan')
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        # count==0 时(例如一个epoch内所有batch都被异常检测跳过)返回nan而不是
        # 除零崩溃——4669591 ep120 全部554步都被跳过，触发了这个ZeroDivisionError
        # 直接杀死了训练进程，本应只是"这个epoch没有有效数据可汇报"。
        if self.count == 0:
            return float('nan')
        return self.total / self.count

    @property
    def max(self):
        if not self.deque:
            return float('nan')
        return max(self.deque)

    @property
    def value(self):
        if not self.deque:
            return float('nan')
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value)


class MetricLogger(object):
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError("'{}' object has no attribute '{}'".format(
            type(self).__name__, attr))

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append(
                "{}: {}".format(name, str(meter))
            )
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        if not header:
            header = ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        log_msg = [
            header,
            '[{0' + space_fmt + '}/{1}]',
            'eta: {eta}',
            '{meters}',
            'time: {time}',
            'data: {data}'
        ]
        if torch.cuda.is_available():
            log_msg.append('max mem: {memory:.0f}')
        log_msg = self.delimiter.join(log_msg)
        MB = 1024.0 * 1024.0
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == len(iterable) - 1:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                if torch.cuda.is_available():
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time),
                        memory=torch.cuda.max_memory_allocated() / MB))
                else:
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time)))
            i += 1
            end = time.time()
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('{} Total time: {} ({:.4f} s / it)'.format(
            header, total_time_str, total_time / len(iterable)))


def setup_for_distributed(is_master):
    """Disable printing when not in master process."""
    builtin_print = builtins.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        force = force or (get_world_size() > 8)
        if is_master or force:
            now = datetime.datetime.now().time()
            builtin_print('[{}] '.format(now), end='')
            builtin_print(*args, **kwargs)

    builtins.print = print


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def init_distributed_mode(args):
    if args.dist_on_itp:
        print('******* in itp mode *********')
        args.rank = int(os.environ['OMPI_COMM_WORLD_RANK'])
        args.world_size = int(os.environ['OMPI_COMM_WORLD_SIZE'])
        args.gpu = int(os.environ['OMPI_COMM_WORLD_LOCAL_RANK'])
        args.dist_url = "tcp://%s:%s" % (os.environ['MASTER_ADDR'], os.environ['MASTER_PORT'])
        os.environ['LOCAL_RANK'] = str(args.gpu)
        os.environ['RANK'] = str(args.rank)
        os.environ['WORLD_SIZE'] = str(args.world_size)
        print(args.rank, args.world_size, args.gpu, args.dist_url, args.dist_on_itp)
    elif 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        print('******* in rank mode *********')
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ['WORLD_SIZE'])
        print(f'master addr {os.environ["MASTER_ADDR"]}, port {os.environ["MASTER_PORT"]}')
        args.gpu = args.rank % torch.cuda.device_count()
    elif 'SLURM_PROCID' in os.environ:
        print('******* in slurm mode *********')
        args.rank = int(os.environ['SLURM_PROCID'])
        args.world_size = int(os.environ.get('SLURM_NTASKS'))
        args.gpu = args.rank % torch.cuda.device_count()
    else:
        print('******* in none mode *********')
        print('Not using distributed mode')
        setup_for_distributed(is_master=True)
        args.distributed = False
        return

    args.distributed = True

    torch.cuda.set_device(args.gpu)
    args.dist_backend = 'nccl'
    print('| distributed init (rank {}): {}, gpu {}'.format(
        args.rank, args.dist_url, args.gpu), flush=True)

    device_id = torch.device('cuda', args.gpu)
    torch.distributed.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                         world_size=args.world_size, rank=args.rank, device_id=device_id)

    torch.distributed.barrier()
    setup_for_distributed(args.rank == 0)


class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self):
        self._scaler = torch.cuda.amp.GradScaler()

    def __call__(self, loss, optimizer, clip_grad=None, parameters=None, create_graph=False,
                 update_grad=True, skip_step_if_norm_gt=None):
        """skip_step_if_norm_gt: 若不为None，梯度范数(裁剪前的原始值)超过此阈值时，
        把梯度清零后再正常调用 scaler.step()/update()（AdamW面对全零梯度只有
        极微小的weight decay效应，不会真正污染参数/动量）。
        注意：不能靠"跳过 scaler.step()/update() 本身"来丢弃这次更新——GradScaler
        要求 unscale_() 与 step()/update() 严格配对，跳过 step()/update() 会导致
        下一次调用 unscale_() 时抛出
        "RuntimeError: unscale_() has already been called on this optimizer
        since the last update()"（2026-07-08 dev节点集成测试实测触发，注意CPU上
        GradScaler会静默disable不会暴露这个问题，必须在GPU上测试这条路径）。
        DDP下梯度同步发生在 backward() 内部(DDP hooks)，backward()返回后各rank
        梯度已经是all-reduce平均值，故此处的 norm 在各rank间天然一致，
        不需要额外的all_reduce同步来保证skip决策跨rank一致。
        返回 (norm, skipped)。"""
        self._scaler.scale(loss).backward(create_graph=create_graph)
        norm = None
        skipped = False
        if update_grad:
            if clip_grad is not None:
                assert parameters is not None
                self._scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            else:
                self._scaler.unscale_(optimizer)
                norm = get_grad_norm_(parameters)

            norm_bad = not torch.isfinite(norm) or (
                skip_step_if_norm_gt is not None and float(norm) > skip_step_if_norm_gt)
            if norm_bad:
                skipped = True
                for group in optimizer.param_groups:
                    for p in group['params']:
                        if p.grad is not None:
                            p.grad.zero_()
            self._scaler.step(optimizer)
            self._scaler.update()
        return norm, skipped

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)


def get_grad_norm_(parameters, norm_type: float = 2.0) -> torch.Tensor:
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.)
    device = parameters[0].grad.device
    if norm_type == inf:
        total_norm = max(p.grad.detach().abs().max().to(device) for p in parameters)
    else:
        total_norm = torch.norm(
            torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]),
            norm_type,
        )
    return total_norm


def add_weight_decay(model, weight_decay=1e-5, skip_list=()):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # 2026-07-24修复：seqTransDecoder的LayerNorm gain(norm1/2/3.weight)原来因为
        # 是1维参数被划进weight_decay=0的组——没有任何力量把它拉回来，诊断实验证实
        # 这正是event模型反复崩溃的根因：seqTransDecoder.layers.1.norm3.weight在
        # ep105-115完全平稳(mean~0.83)，ep118起单向失控增长(ep129涨到1.67，
        # 1017/1024个通道同步上涨，没有一个通道下降)，随后FFN输入方差被放大到
        # 触发数值爆炸。这里恢复给这批LayerNorm gain加weight_decay，其余1维参数
        # (bias、diffloss相关、flow_loss内部的LN)保持原样不动，改动范围仅限于
        # 已经定位到问题的这批参数。
        is_decoder_norm_gain = (
            name.startswith('seqTransDecoder.layers.') and '.norm' in name and name.endswith('.weight')
        )
        if is_decoder_norm_gain:
            decay.append(param)
        elif len(param.shape) == 1 or name.endswith(".bias") or name in skip_list or 'diffloss' in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {'params': no_decay, 'weight_decay': 0.},
        {'params': decay, 'weight_decay': weight_decay},
    ]


def _strip_frozen_t5(sd):
    """Drop the frozen T5-large encoder params from a state_dict (t5_model.*).
    T5 is reloaded from pretrained at model __init__, so it never needs saving;
    excluding it shrinks each checkpoint by ~6GB. Load with strict=False."""
    if sd is None:
        return None
    return {k: v for k, v in sd.items() if not k.startswith('t5_model.')}


def save_model(output_path, epoch, model_without_ddp, optimizer, loss_scaler, ema_params=None, epoch_name=None, best_val=None):
    if epoch_name is None:
        epoch_name = str(epoch)
    output_dir = Path(output_path)
    checkpoint_path = output_dir / ('%s.pth' % epoch_name)

    if ema_params is not None:
        ema_state_dict = copy.deepcopy(model_without_ddp.state_dict())
        for i, (name, _value) in enumerate(model_without_ddp.named_parameters()):
            assert name in ema_state_dict
            ema_state_dict[name] = ema_params[i]
    else:
        ema_state_dict = None

    to_save = {
        'model': _strip_frozen_t5(model_without_ddp.state_dict()),
        'model_ema': _strip_frozen_t5(ema_state_dict),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'scaler': loss_scaler.state_dict(),
        'best_val': best_val,
    }
    save_on_master(to_save, checkpoint_path)


def save_model_simplified(output_path, epoch, model_without_ddp, ema_params=None, epoch_name=None):
    if epoch_name is None:
        epoch_name = str(epoch)
    output_dir = Path(output_path)
    checkpoint_path = output_dir / ('%s.pth' % epoch_name)

    if ema_params is not None:
        ema_state_dict = copy.deepcopy(model_without_ddp.state_dict())
        for i, (name, _value) in enumerate(model_without_ddp.named_parameters()):
            assert name in ema_state_dict
            ema_state_dict[name] = ema_params[i]
    else:
        ema_state_dict = None

    to_save = {
        'model': _strip_frozen_t5(model_without_ddp.state_dict()),
        'model_ema': _strip_frozen_t5(ema_state_dict),
        'epoch': epoch,
    }
    save_on_master(to_save, checkpoint_path)


def all_reduce_mean(x):
    world_size = get_world_size()
    if world_size > 1:
        x_reduce = torch.tensor(x).cuda()
        dist.all_reduce(x_reduce)
        x_reduce /= world_size
        return x_reduce.item()
    else:
        return x
