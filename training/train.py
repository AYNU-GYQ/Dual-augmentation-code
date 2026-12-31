import os
import re
import random
import inspect
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support

from training.losses import build_criterion
from training.ema import ModelEMA
from training.mixup import MixupCutMix, mix_criterion
from training import tta as tta_module

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_safe_name(model_name: str) -> str:
    return re.sub(r'[^a-zA-Z0-9]', '_', model_name.lower())


def is_main_process():
    if 'LOCAL_RANK' in os.environ:
        local_rank = int(os.environ['LOCAL_RANK'])
        return local_rank == 0
    return True


def get_world_size():
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


def get_rank():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def is_distributed():
    return dist.is_available() and dist.is_initialized()


def _split_decay_params(params):
    """
    按「是否应施加权重衰减」把参数拆成两组。

    ⚠️ 历史坑（2026-09-07 修复）
    ----------------------------
    旧实现把同一个 weight_decay 施加到**所有**参数，包括 bias、LayerNorm.weight、
    BatchNorm.weight。这些 1D 参数的作用是"平移/缩放分布"，把它们往 0 拉会直接
    破坏归一化层的统计量。wd=1e-4 时看不出来，本项目 V2/V3 把 wd 提到 5e-2~6e-2
    （相对基线 1e-4 放大 500 倍）后，这一缺陷被急剧放大。

    同时这里会顺带丢掉 requires_grad=False 的参数：旧实现把它们也交给优化器，
    虽然不更新梯度，但 AdamW 的 decoupled decay **仍会**把它们往 0 衰减。

    Returns:
        (decay_params, no_decay_params)
    """
    decay, no_decay = [], []
    for p in params:
        if not p.requires_grad:
            continue
        # 1D 参数 = bias / LayerNorm / BatchNorm 的仿射参数，一律免衰减
        (no_decay if p.dim() <= 1 else decay).append(p)
    return decay, no_decay


def create_optimizer(model, optimizer_config, use_layerwise_lr=True):
    opt_type = optimizer_config.get('type', 'AdamW').lower()
    base_lr = optimizer_config.get('lr', 1e-4)
    weight_decay = optimizer_config.get('weight_decay', 1e-5)
    betas = optimizer_config.get('betas', (0.9, 0.999))
    # 归一化层 / bias 免权重衰减（默认开启；置 false 可复现旧行为）
    no_decay_groups = bool(optimizer_config.get('no_decay_groups', True))

    def _make_groups(params, lr, wd):
        """单个参数组 -> 优化器参数组（必要时拆成衰减/免衰减两组）。"""
        if not no_decay_groups or wd == 0:
            return [{'params': params, 'lr': lr, 'weight_decay': wd}]
        decay, no_decay = _split_decay_params(params)
        out = []
        if decay:
            out.append({'params': decay, 'lr': lr, 'weight_decay': wd})
        if no_decay:
            out.append({'params': no_decay, 'lr': lr, 'weight_decay': 0.0})
        return out

    if use_layerwise_lr and hasattr(model, 'get_param_groups'):
        sig = inspect.signature(model.get_param_groups)
        params = {}
        if 'lr_scale_backbone' in sig.parameters:
            params['lr_scale_backbone'] = optimizer_config.get('lr_scale_backbone', 0.1)
        if 'lr_scale_head' in sig.parameters:
            params['lr_scale_head'] = optimizer_config.get('lr_scale_head', 1.0)
        if 'lr_scale_transformer' in sig.parameters:
            params['lr_scale_transformer'] = optimizer_config.get('lr_scale_transformer', 0.5)
        if 'lr_scale_cnn' in sig.parameters:
            params['lr_scale_cnn'] = optimizer_config.get('lr_scale_cnn', 0.1)

        param_groups = model.get_param_groups(**params)
        opt_params = []
        for group in param_groups:
            lr = base_lr * group.get('lr_scale', 1.0)
            opt_params.extend(_make_groups(group['params'], lr, weight_decay))

        if opt_type == 'sgd':
            momentum = optimizer_config.get('momentum', 0.9)
            return optim.SGD(opt_params, momentum=momentum)
        else:
            return optim.AdamW(opt_params, betas=betas)

    all_params = list(model.parameters())
    flat = []
    flat.extend(_make_groups(all_params, base_lr, weight_decay))

    if opt_type == 'sgd':
        momentum = optimizer_config.get('momentum', 0.9)
        return optim.SGD(flat, momentum=momentum)
    else:
        return optim.AdamW(flat, betas=betas)


def create_scheduler(optimizer, config, steps_per_epoch=None):
    """
    构造学习率调度器。

    相比原实现新增 warmup：Transformer 系骨干（MaxViT 含 window/grid attention）
    在微调初期直接上目标学习率容易把预训练特征"打散"，加入线性 warmup 后收敛更稳、
    最终精度通常更高。config 里 `warmup_epochs: 0`（默认）即完全保持历史行为。
    """
    if config is None:
        return None
    sched_type = config.get('type', 'cosine').lower()
    per_batch = config.get('per_batch', False)

    if sched_type == 'steplr':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=config.get('step_size', 20), gamma=config.get('gamma', 0.5))
    elif sched_type == 'cosine':
        T_max = config.get('T_max', 80)
        if per_batch and steps_per_epoch:
            T_max = T_max * steps_per_epoch
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=config.get('eta_min', 1e-7))
    else:
        T_0 = config.get('T_0', 10)
        if per_batch and steps_per_epoch:
            T_0 = T_0 * steps_per_epoch
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=T_0, T_mult=config.get('T_mult', 2), eta_min=config.get('eta_min', 1e-6))

    warmup_epochs = int(config.get('warmup_epochs', 0) or 0)
    if warmup_epochs > 0:
        warmup_iters = warmup_epochs * (steps_per_epoch if (per_batch and steps_per_epoch) else 1)
        warmup = optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=float(config.get('warmup_start_factor', 0.01)),
            total_iters=warmup_iters,
        )
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, scheduler], milestones=[warmup_iters]
        )
        if is_main_process():
            print(f"  🔥 LR warmup: {warmup_epochs} epochs "
                  f"({warmup_iters} steps, start_factor={config.get('warmup_start_factor', 0.01)})")

    scheduler.per_batch = per_batch
    return scheduler


def _infer_class_counts(train_loader, num_classes_hint=None):
    """从 Dataset 统计每类样本数（用于类别均衡损失 / LDAM 间隔）。"""
    dataset = getattr(train_loader, "dataset", None)
    samples = getattr(dataset, "samples", None)
    if not samples:
        return None
    labels = [int(lab) for _, lab in samples]
    if not labels:
        return None
    num_classes = num_classes_hint or (max(labels) + 1)
    counts = [0] * int(num_classes)
    for lab in labels:
        if 0 <= lab < len(counts):
            counts[lab] += 1
    return counts


def _unwrap(model):
    return model.module if hasattr(model, "module") else model


def _model_expects_labels(model) -> bool:
    """模型是否需要在 forward 中传入 labels（余弦 / 间隔分类头需要）。"""
    return getattr(_unwrap(model), "head_type", "linear") != "linear"


def _build_prior_bias(config, enhance, num_classes, device):
    """
    构造先验校正偏置；未启用时返回 None。

    配置来源（后者覆盖前者）：config['prior_correction'] 与 enhance['prior_correction']。
    任一侧写了 {"enabled": true} 即生效，便于在 benchmark 里按模型单独开关。
    """
    cfg = dict(config.get('prior_correction', {}) or {})
    cfg.update(enhance.get('prior_correction', {}) or {})
    if not cfg.get('enabled', False):
        return None

    from training.prior import build_prior_bias

    processed_root = config.get('data', {}).get('processed_root', './data/obwx_processed')
    raw_root = config.get('data', {}).get('raw_root', './data/obwx_raw')
    tau = float(cfg.get('tau', 1.0))
    mode = str(cfg.get('mode', 'raw'))
    eps_count = float(cfg.get('eps_count', 0.05))

    bias = build_prior_bias(
        processed_root=processed_root,
        raw_root=raw_root,
        tau=tau,
        mode=mode,
        eps_count=eps_count,
    )
    if num_classes is not None and bias.numel() != num_classes:
        # 类数对不上说明类别顺序或数据集变了，此时**必须**报错而不是静默错加，
        # 否则偏置整体错位会让精度暴跌且毫无提示。
        raise ValueError(
            f"先验校正偏置维度 {bias.numel()} 与模型类数 {num_classes} 不一致，"
            f"请检查 data/processed_root 与 class_mapping.json 是否匹配。"
        )
    bias = bias.to(device)
    if is_main_process():
        print(f"  📐 先验校正: mode={mode}, tau={tau}, eps={eps_count}, "
              f"bias span=[{bias.min():.3f}, {bias.max():.3f}]")
    return bias


def _apply_prior_bias(outputs, prior_bias, tta_probs=False):
    """把先验偏置加到 logits 上；TTA 返回概率时先在 log 空间还原。"""
    if prior_bias is None:
        return outputs
    if tta_probs:
        return torch.log(outputs.clamp_min(1e-8)) + prior_bias
    return outputs + prior_bias


def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def gather_tensors_with_lengths(tensor, dst=0):
    """
    跨卡聚合不等长张量。输入的 tensor 必须在 GPU 上。
    """
    if not is_distributed():
        return tensor
    world_size = get_world_size()
    rank = get_rank()
    local_len = torch.tensor([tensor.shape[0]], dtype=torch.long, device=tensor.device)
    all_lens = [torch.zeros(1, dtype=torch.long, device=tensor.device) for _ in range(world_size)]
    dist.all_gather(all_lens, local_len)
    all_lens = [int(l.item()) for l in all_lens]
    max_len = max(all_lens)
    if tensor.shape[0] < max_len:
        pad_size = max_len - tensor.shape[0]
        pad_shape = list(tensor.shape)
        pad_shape[0] = pad_size
        padded_tensor = torch.cat([tensor, torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)], dim=0)
    else:
        padded_tensor = tensor
    gathered = [torch.zeros_like(padded_tensor) for _ in range(world_size)]
    dist.all_gather(gathered, padded_tensor)
    valid_tensors = [gathered[i][:length] for i, length in enumerate(all_lens)]
    if rank == dst:
        return torch.cat(valid_tensors, dim=0)
    else:
        return None


def all_reduce_metrics(*tensors, device=None):
    """
    跨卡求和指标，支持 GPU 张量。单卡直接返回标量。
    """
    if not is_distributed():
        return [t.item() if torch.is_tensor(t) else t for t in tensors]

    # 自动获取当前 GPU 设备
    if device is None:
        device = torch.device('cuda', get_rank())

    results = []
    for t in tensors:
        if not torch.is_tensor(t):
            t = torch.tensor(t, dtype=torch.float32, device=device)
        else:
            # 确保在正确的设备和 float32
            t = t.clone().detach().to(device=device, dtype=torch.float32)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        results.append(t.item())
    return results


def train_model(model, model_name, train_loader, val_loader, test_loader,
                config, optimizer_config, scheduler_config=None, enhance=None):
    """
    训练并在测试集上评估。

    Args:
        enhance: 训练增强项字典（缺省时全部关闭，行为与历史版本一致）。
                 支持键：
                   loss    -> {"type": "ce"|"cb"|"focal", "label_smoothing": 0.1, ...}
                   ema     -> {"enabled": True, "decay": 0.9995, "warmup_steps": 200}
                   mixup   -> {"enabled": True, "prob": 0.5, "mixup_alpha": 0.4,
                               "cutmix_alpha": 0.5, "switch_prob": 0.25}
                   tta     -> {"enabled": True, "scales": [1.0], "rotations": [0.0]}
                   warmup_epochs / warmup_start_factor -> 透传给 scheduler_config
                   progressive_unfreeze -> {"enabled": True, "epochs": [3, 8]}
    """
    enhance = enhance or {}
    # 分布式初始化
    local_rank = os.environ.get('LOCAL_RANK')
    if local_rank is not None:
        local_rank = int(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend='nccl')
        device = torch.device(f'cuda:{local_rank}')
        model = model.to(device)
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
        if local_rank == 0:
            print(f"  🚀 Using DDP with {get_world_size()} GPUs")
    else:
        device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        num_gpus = torch.cuda.device_count()
        if num_gpus > 1:
            print(f"  🚀 Using DataParallel with {num_gpus} GPUs")
            model = nn.DataParallel(model)
        else:
            if is_main_process():
                print("  💻 Using single GPU")

    os.makedirs(config['output']['model_save_path'], exist_ok=True)
    os.makedirs(config['output']['results_path'], exist_ok=True)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main_process():
        print(f"{model_name}: {total_params:,} params, {trainable_params:,} trainable")

    use_layerwise_lr = config.get('use_layerwise_lr', True)
    optimizer = create_optimizer(model, optimizer_config, use_layerwise_lr)
    steps_per_epoch = len(train_loader)
    # warmup 由 enhance 透传给 scheduler_config（见 docstring）。
    # 不显式合并的话，enhance 里配的 warmup_epochs 会被静默忽略 —— 不会报错，
    # 只是"以为开了 warmup 其实没开"，排查成本极高。
    scheduler_config = dict(scheduler_config or {})
    for _wk in ("warmup_epochs", "warmup_start_factor"):
        if _wk in enhance:
            scheduler_config[_wk] = enhance[_wk]
    scheduler = create_scheduler(optimizer, scheduler_config, steps_per_epoch)

    # 损失函数：默认保持历史的"标签平滑 0.1"，可由 enhance.loss 覆盖
    loss_cfg = dict(config.get('loss', {}) or {})
    loss_cfg.update(enhance.get('loss', {}) or {})
    num_classes_hint = getattr(_unwrap(model), 'num_classes', None)
    class_counts = None
    if str(loss_cfg.get('type', 'ce')).lower() != 'ce' or \
            str(getattr(_unwrap(model), 'head_type', 'linear')) == 'ldam':
        class_counts = _infer_class_counts(train_loader, num_classes_hint)
    criterion = build_criterion(loss_cfg, class_counts=class_counts,
                                num_classes=num_classes_hint)

    # Mixup / CutMix
    mix_cfg = dict(config.get('mixup', {}) or {})
    mix_cfg.update(enhance.get('mixup', {}) or {})
    mixer = None
    if mix_cfg.get('enabled', False):
        mixer = MixupCutMix(
            mixup_alpha=float(mix_cfg.get('mixup_alpha', 0.4)),
            cutmix_alpha=float(mix_cfg.get('cutmix_alpha', 0.5)),
            prob=float(mix_cfg.get('prob', 0.5)),
            switch_prob=float(mix_cfg.get('switch_prob', 0.25)),
        )

    # EMA
    ema_cfg = dict(config.get('ema', {}) or {})
    ema_cfg.update(enhance.get('ema', {}) or {})
    ema = None
    if ema_cfg.get('enabled', False):
        ema = ModelEMA(
            model,
            decay=float(ema_cfg.get('decay', 0.9995)),
            warmup_steps=int(ema_cfg.get('warmup_steps', 200)),
            device=device,
        )

    # TTA（仅测试阶段）
    tta_cfg = tta_module.build_tta_config(dict(config.get('tta', {}) or {}))
    tta_cfg.update(tta_module.build_tta_config(enhance.get('tta', {}) or {}))
    if tta_cfg['enabled'] and is_main_process():
        print(f"  🔍 TTA: scales={tta_cfg['scales']}, rotations={tta_cfg['rotations']}")

    # 先验校正（post-hoc，仅作用于 val/test 的 logits，不影响训练）
    # 原理与实测依据见 training/prior.py 的模块文档。
    prior_bias = _build_prior_bias(config, enhance, num_classes_hint, device)

    expects_labels = _model_expects_labels(model)

    scaler = GradScaler('cuda') if torch.cuda.is_available() else None

    epochs = config['training']['epochs']
    model_save_path = config['output']['model_save_path']
    safe_name = get_safe_name(model_name)
    best_val_threshold = config.get('best_val_threshold', 0.1)
    grad_clip_norm = config.get('grad_clip_norm', 1.0)

    best_val_acc = 0.0
    train_losses, train_accs, val_accs = [], [], []

    # 渐进式解冻（config.yaml 里的 unfreeze_epoch / lr_reduce_factor 此前一直是死配置）
    pu_cfg = dict(config.get('progressive_unfreeze', {}) or {})
    pu_cfg.update(enhance.get('progressive_unfreeze', {}) or {})
    unfreeze_plan = {}
    if pu_cfg.get('enabled', False):
        epochs_list = [int(e) for e in pu_cfg.get('epochs', [])]
        stages_list = [int(s) for s in pu_cfg.get('stages', [])]
        if len(epochs_list) != len(stages_list):
            logger.warning("⚠️ progressive_unfreeze 的 epochs 与 stages 长度不一致，已忽略。")
        else:
            unfreeze_plan = dict(zip(epochs_list, stages_list))
            if is_main_process():
                print(f"  🔓 渐进式解冻计划: {unfreeze_plan}")
    lr_reduce_factor = float(pu_cfg.get('lr_reduce_factor',
                                        config.get('lr_reduce_factor', 0.5)))

    for epoch in range(epochs):
        if is_distributed() and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)

        # ---- 到点解冻 ----
        if epoch in unfreeze_plan:
            core = _unwrap(model)
            stage_idx = unfreeze_plan[epoch]
            if hasattr(core, 'unfreeze_from'):
                core.unfreeze_from(stage_idx)
            else:
                for p in core.parameters():
                    p.requires_grad = True
            # 解冻后通常需要降学习率：同步调整 optimizer 与 scheduler 的 base_lrs
            for group in optimizer.param_groups:
                group['lr'] *= lr_reduce_factor
            if scheduler is not None and hasattr(scheduler, 'base_lrs'):
                scheduler.base_lrs = [g['lr'] for g in optimizer.param_groups]
            if is_main_process():
                print(f"  🔓 Epoch {epoch}: 解冻 stage>={stage_idx}，"
                      f"学习率 ×{lr_reduce_factor}")

        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f'{model_name} Epoch {epoch+1}/{epochs}', disable=not is_main_process())
        for batch_idx, (inputs, labels) in enumerate(pbar):
            if (labels == -1).any():
                valid_mask = labels != -1
                inputs = inputs[valid_mask]
                labels = labels[valid_mask]
                if inputs.size(0) == 0:
                    continue
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # ---- Mixup / CutMix ----
            y_a, y_b, lam = labels, labels, 1.0
            if mixer is not None:
                inputs, y_a, y_b, lam = mixer(inputs, labels)

            optimizer.zero_grad()

            head_labels = y_a if expects_labels else None
            if scaler:
                with autocast('cuda'):
                    outputs = model(inputs, head_labels) if expects_labels else model(inputs)
                    loss = mix_criterion(criterion, outputs, y_a, y_b, lam)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs, head_labels) if expects_labels else model(inputs)
                loss = mix_criterion(criterion, outputs, y_a, y_b, lam)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()

            if ema is not None:
                ema.update(model)

            if scheduler and scheduler.per_batch:
                scheduler.step()

            train_loss += loss.item()
            _, preds = outputs.max(1)
            train_total += y_a.size(0)
            train_correct += preds.eq(y_a).sum().item()

            if batch_idx % 20 == 0 and is_main_process():
                current_acc = 100. * preds.eq(y_a).sum().item() / max(y_a.size(0), 1)
                pbar.set_postfix({'Loss': f'{loss.item():.4f}', 'Acc': f'{current_acc:.2f}%'})

        if scheduler and not scheduler.per_batch:
            scheduler.step()

        # ===== 训练指标聚合（使用 device） =====
        if is_distributed():
            train_loss, train_correct, train_total = all_reduce_metrics(
                train_loss, train_correct, train_total, device=device
            )
        train_acc = 100 * train_correct / train_total if train_total > 0 else 0

        model.eval()
        val_correct = 0
        val_total = 0
        # 与训练循环一致：数据集里可能出现 -1 占位标签（训练侧已过滤），
        # 验证侧此前没有过滤 —— 一旦 val 混进 -1，preds.eq(labels) 永远是假，
        # val_acc 会被死死压成 0.00% 且没有任何报错，极易被误判成"模型坏了"。
        val_skipped = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                if (labels == -1).any():
                    valid_mask = labels != -1
                    val_skipped += int((~valid_mask).sum().item())
                    inputs = inputs[valid_mask]
                    labels = labels[valid_mask]
                    if inputs.size(0) == 0:
                        continue
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                if scaler:
                    with autocast('cuda'):
                        # EMA 开启时用 EMA 权重做验证，保证"选出的 best"就是最终测试的权重
                        outputs = ema.eval_forward(inputs) if ema is not None else model(inputs)
                else:
                    outputs = ema.eval_forward(inputs) if ema is not None else model(inputs)
                outputs = _apply_prior_bias(outputs, prior_bias)
                _, preds = outputs.max(1)
                val_total += labels.size(0)
                val_correct += preds.eq(labels).sum().item()

        if val_skipped > 0 and is_main_process():
            logger.warning(
                f"⚠️ 验证集出现 {val_skipped} 个 -1 占位标签，本轮已跳过；"
                f"请检查数据切分（这类标签不报错，只会静默压低 val_acc）。"
            )

        # ===== 验证指标聚合（使用 device） =====
        if is_distributed():
            val_total, val_correct = all_reduce_metrics(val_total, val_correct, device=device)
        val_acc = 100 * val_correct / val_total if val_total > 0 else 0
        # 注意：用 max 而不是 param_groups[0]。
        # 开了 LLRD（layer_decay）后第 0 组是衰减最狠的 stem，其 lr 只有基础 lr 的
        # decay^n_layers 倍（0.75^4 ≈ 0.316），打印出来会让人误以为"学习率卡住了"。
        current_lr = max(g['lr'] for g in optimizer.param_groups)

        if is_main_process():
            lr_str = f'{current_lr:.2e}' if current_lr < 1e-4 else f'{current_lr:.6f}'
            print(f'Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, LR: {lr_str}')

        train_losses.append(train_loss / len(train_loader) if train_total > 0 else 0)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        if val_acc > best_val_acc + best_val_threshold:
            best_val_acc = val_acc
            raw_model = model.module if hasattr(model, 'module') else model
            model_filename = f"best_{safe_name}.pth"
            # EMA 开启时保存 EMA 权重（与验证时所用权重一致）
            state_dict = ema.ema.state_dict() if ema is not None else raw_model.state_dict()
            torch.save(state_dict, os.path.join(model_save_path, model_filename))
            if is_main_process():
                print(f"  -> Saved best model (Val Acc: {val_acc:.2f}%"
                      f"{', EMA权重' if ema is not None else ''})")

    # 测试
    model_path = os.path.join(model_save_path, f"best_{safe_name}.pth")
    raw_model = model.module if hasattr(model, 'module') else model
    if os.path.exists(model_path):
        raw_model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        if is_main_process():
            print(f"Loaded best model for testing: {model_path}")
    else:
        if is_main_process():
            print(f"Warning: Best model not found at {model_path}, using current model for testing")

    model.eval()
    all_preds = []
    all_labels = []
    gray_norm = bool(config.get('augmentation', {}).get('gray_norm', False))
    tta_mean = ((0.485 + 0.456 + 0.406) / 3.0,) * 3 if gray_norm else tta_module.IMAGENET_MEAN
    tta_std = ((0.229 + 0.224 + 0.225) / 3.0,) * 3 if gray_norm else tta_module.IMAGENET_STD

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc='Testing', disable=not is_main_process()):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if tta_cfg['enabled']:
                outputs = tta_module.tta_predict(
                    model, inputs,
                    scales=tta_cfg['scales'], rotations=tta_cfg['rotations'],
                    mean=tta_mean, std=tta_std,
                    amp=scaler is not None,
                    return_probs=tta_cfg['probs'],
                )
            elif scaler:
                with autocast('cuda'):
                    outputs = model(inputs)
            else:
                outputs = model(inputs)
            outputs = _apply_prior_bias(outputs, prior_bias,
                                        tta_probs=bool(tta_cfg['probs']))
            _, preds = outputs.max(1)
            # 保留 GPU 张量，不转 cpu
            all_preds.append(preds)
            all_labels.append(labels)

    test_acc = 0.0
    precision = 0.0
    recall = 0.0
    f1 = 0.0

    if all_preds:
        # 合并 GPU 张量
        preds_tensor = torch.cat(all_preds, dim=0)
        labels_tensor = torch.cat(all_labels, dim=0)
        
        if is_distributed():
            # gather 在 GPU 上完成
            gathered_preds = gather_tensors_with_lengths(preds_tensor, dst=0)
            gathered_labels = gather_tensors_with_lengths(labels_tensor, dst=0)
            
            if is_main_process() and gathered_preds is not None:
                preds_np = gathered_preds.cpu().numpy()
                labels_np = gathered_labels.cpu().numpy()
            else:
                preds_np = np.array([])
                labels_np = np.array([])
        else:
            preds_np = preds_tensor.cpu().numpy()
            labels_np = labels_tensor.cpu().numpy()

        if is_main_process() and len(preds_np) > 0:
            test_acc = 100.0 * (preds_np == labels_np).sum() / len(preds_np)
            precision, recall, f1, _ = precision_recall_fscore_support(
                labels_np, preds_np, average='weighted', zero_division=0
            )
            print(f"Test Acc: {test_acc:.2f}%, Best Val Acc: {best_val_acc:.2f}%, F1: {f1:.4f}")

    if is_distributed() and dist.is_initialized():
        dist.destroy_process_group()

    return {
        'model_name': model_name,
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'train_losses': train_losses,
        'train_accuracies': train_accs,
        'val_accuracies': val_accs
    }