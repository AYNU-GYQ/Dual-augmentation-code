"""
training/train_supcon.py
========================
方案 3 专用训练器：CE（只算可评测类）+ SupCon（全部样本含仅训练类做负样本）。

为什么不能复用 training/train.py 的 train_model
----------------------------------------------
train_model 的每一步都是 `outputs = model(inputs)` → `criterion(outputs, labels)`，
即"损失函数只能看到 logits"。而 SupCon 的loss必须作用在**对比投影头的归一化特征**上，
这部分信息不在 logits 里，也塞不进去（把 loss 以 0 系数加到 logits 上，梯度恒为 0）。
所以方案 3 需要一个能拿到 `proj` 的训练循环 —— 就是这个文件。

为了把"重复实现"的风险压到最低，本文件**复用** training.train 的既有组件：
    create_optimizer / create_scheduler / ModelEMA
    data.dataset.get_transform / tta 模块 / sklearn 指标口径
返回值与 train_model **逐字段一致**（test_accuracy / best_val_accuracy /
precision / recall / f1_score / train_* / val_*），因此两个训练器产出的结果 JSON
可以直接放进同一张表里对比。

训练期 batch 的形状约定
----------------------
train_loader 由 training.void_class.TwoCropDataset 产生，batch 为
    inputs : (B, 2, C, H, W)   同一张图的两个随机增强视图
    labels : (B,)              重排后的标签（可评测类 < n_eval，仅训练类 >= n_eval）
注意 (B,2,C,H,W) 会让一次前向的样本数翻倍，显存不够时把 batch_size 减半。
"""
import os
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support

from training.void_class import SupConLoss
from training.train import (create_optimizer, create_scheduler,
                            get_safe_name, is_main_process)
from training.ema import ModelEMA
from training import tta as tta_module

logger = logging.getLogger(__name__)


def _label_smoothing(config, enhance):
    loss_cfg = dict(config.get('loss', {}) or {})
    loss_cfg.update(enhance.get('loss', {}) or {})
    return float(loss_cfg.get('label_smoothing', 0.1))


def train_supcon(model, model_name, train_loader, val_loader, test_loader,
                 config, optimizer_config, scheduler_config=None,
                 enhance=None, supcon_temperature=0.07, supcon_weight=0.5,
                 supcon_pos_mode="view", two_crop=True):
    """
    Args:
        model: SupConFusionClassifier；model.num_classes = n_eval（可评测类数）
        supcon_weight: SupCon 项系数（默认 0.5；0 即退化为"只在可评测类上做 CE"）
        supcon_pos_mode:
            "view"  = 本文：同一原图的两个增强视图互为正样本（|P(i)|=1，默认）
            "label" = 原版 SupCon：批次内同标签视图为正样本（论文表 3 的 E 行，
                      配合 two_crop=False 走单视图批次，用于实证「少样本下原版
                      SupCon 因正样本缺失而失效」这一论断）
        two_crop: 训练批次是否为 (B,2,C,H,W) 双视图
    """
    enhance = enhance or {}
    device = torch.device(config.get('device', 'cuda')
                          if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    os.makedirs(config['output']['model_save_path'], exist_ok=True)
    os.makedirs(config['output']['results_path'], exist_ok=True)

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{model_name}: {total_params:,} params, {trainable:,} trainable")

    core = model.module if hasattr(model, 'module') else model
    n_eval = int(getattr(core, 'num_classes', -1))
    if n_eval <= 0:
        raise ValueError("SupCon 模型缺少 num_classes（应等于可评测类数）")

    optimizer = create_optimizer(
        model, optimizer_config, bool(config.get('use_layerwise_lr', True)))
    steps_per_epoch = len(train_loader)
    scheduler_config = dict(scheduler_config or {})
    for wk in ("warmup_epochs", "warmup_start_factor"):
        if wk in enhance:
            scheduler_config[wk] = enhance[wk]
    scheduler = create_scheduler(optimizer, scheduler_config, steps_per_epoch)

    label_smoothing = _label_smoothing(config, enhance)
    supcon_criterion = SupConLoss(temperature=supcon_temperature,
                                  pos_mode=supcon_pos_mode)
    supcon_weight = float(supcon_weight or 0.0)
    two_crop = bool(two_crop)
    print(f"🔗 SupCon: pos_mode={supcon_pos_mode} | two_crop={two_crop}"
          f"{'  （原版 SupCon 对照，正样本来自批次内同类共现）' if supcon_pos_mode == 'label' else ''}")
    # 记录整轮训练中「至少有一个正样本的锚点比例」的均值 —— label 模式下
    # 该值直接量化原版 SupCon 的正样本稀缺程度，是 §3.2 论断的实证数字。
    pos_rate_hist = []

    # 方案 3 不建议配 Mixup：软标签会让 SupCon 的正样本关系失去语义
    if config.get('mixup', {}).get('enabled', False) or enhance.get('mixup', {}).get('enabled', False):
        print("⚠️ SupCon 训练自动忽略 Mixup（软标签破坏正负样本对定义）")

    ema_cfg = dict(config.get('ema', {}) or {})
    ema_cfg.update(enhance.get('ema', {}) or {})
    use_ema = bool(ema_cfg.get('enabled', False))
    ema = None
    if use_ema:
        ema = ModelEMA(model, decay=float(ema_cfg.get('decay', 0.9995)),
                       warmup_steps=int(ema_cfg.get('warmup_steps', 200)),
                       device=device)

    scaler = GradScaler('cuda') if torch.cuda.is_available() else None
    epochs = int(config['training']['epochs'])
    model_save_path = config['output']['model_save_path']
    safe_name = get_safe_name(model_name)
    best_val_threshold = float(config.get('best_val_threshold', 0.1))
    grad_clip_norm = float(config.get('grad_clip_norm', 1.0))

    best_val_acc = 0.0
    train_losses, train_accs, val_accs = [], [], []

    for epoch in range(epochs):
        model.train()
        run_loss, run_ce, run_sc = 0.0, 0.0, 0.0
        correct, total = 0, 0
        pbar = tqdm(train_loader, desc=f'{model_name} Epoch {epoch+1}/{epochs}',
                    disable=not is_main_process())
        for batch_idx, (inputs, labels) in enumerate(pbar):
            if (labels == -1).any():
                keep = labels != -1
                inputs, labels = inputs[keep], labels[keep]
                if inputs.size(0) == 0:
                    continue
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            def _step():
                if two_crop:
                    logits, proj = model(inputs, labels)
                    # proj 的顺序是 [全部 view0, 全部 view1]，所以标签要拼两遍
                    n_view = proj.size(0) // labels.size(0)
                    sc_labels = labels.repeat(n_view)
                else:
                    # 单视图批次（原版 SupCon 对照）：走 return_proj 让
                    # nn.DataParallel 也能转发，proj 与 labels 一一对应
                    logits, proj = model(inputs, labels, return_proj=True)
                    sc_labels = labels
                # ---- CE：只用可评测类（label < n_eval）的行 ----
                eval_rows = labels < n_eval
                if bool(eval_rows.any()):
                    ce = F.cross_entropy(logits[eval_rows], labels[eval_rows],
                                         label_smoothing=label_smoothing)
                else:
                    ce = logits.sum() * 0.0
                # ---- SupCon：全部样本（含仅训练类）做正负样本 ----
                sc = supcon_criterion(proj, sc_labels) if supcon_weight > 0 \
                    else torch.zeros((), device=device)
                loss = ce + supcon_weight * sc
                return loss, logits, ce, sc

            if scaler:
                with autocast('cuda'):
                    loss, logits, ce, sc = _step()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss, logits, ce, sc = _step()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()

            if ema is not None:
                ema.update(model)
            if scheduler and getattr(scheduler, 'per_batch', False):
                scheduler.step()

            run_loss += float(loss.item())
            run_ce += float(ce.item())
            run_sc += float(sc.item()) if torch.is_tensor(sc) else 0.0
            if supcon_weight > 0:
                pos_rate_hist.append(supcon_criterion.last_pos_rate)
            # 训练期准确率只在可评测行上统计，与 CE 口径一致
            eval_rows = labels < n_eval
            if bool(eval_rows.any()):
                preds = logits[eval_rows].max(1)[1]
                correct += int(preds.eq(labels[eval_rows]).sum().item())
                total += int(eval_rows.sum().item())

            if batch_idx % 20 == 0 and is_main_process():
                cur = 100. * correct / max(total, 1)
                postfix = {'Loss': f'{loss.item():.4f}',
                           'CE': f'{run_ce / (batch_idx + 1):.4f}',
                           'SC': f'{run_sc / (batch_idx + 1):.4f}',
                           'Acc': f'{cur:.2f}%'}
                if pos_rate_hist:
                    # pos% = 本 batch 中有正样本的锚点比例（label 模式下会很低）
                    postfix['pos%'] = f'{100. * pos_rate_hist[-1]:.1f}'
                pbar.set_postfix(postfix)

        if scheduler and not getattr(scheduler, 'per_batch', False):
            scheduler.step()

        train_acc = 100. * correct / total if total > 0 else 0.0
        train_losses.append(run_loss / max(len(train_loader), 1))
        train_accs.append(train_acc)

        # ---- 验证（单视图，普通前向）----
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                if (labels == -1).any():
                    keep = labels != -1
                    inputs, labels = inputs[keep], labels[keep]
                    if inputs.size(0) == 0:
                        continue
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                if ema is not None:
                    outputs = ema.eval_forward(inputs)
                elif scaler:
                    with autocast('cuda'):
                        outputs = model(inputs)
                else:
                    outputs = model(inputs)
                _, preds = outputs.max(1)
                val_total += labels.size(0)
                val_correct += int(preds.eq(labels).sum().item())

        val_acc = 100. * val_correct / val_total if val_total > 0 else 0.0
        val_accs.append(val_acc)
        current_lr = max(g['lr'] for g in optimizer.param_groups)
        if is_main_process():
            print(f'Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, '
                  f'Val Acc: {val_acc:.2f}%, LR: {current_lr:.2e}')

        if val_acc > best_val_acc + best_val_threshold:
            best_val_acc = val_acc
            raw_model = model.module if hasattr(model, 'module') else model
            state_dict = ema.ema.state_dict() if ema is not None else raw_model.state_dict()
            torch.save(state_dict,
                       os.path.join(model_save_path, f"best_{safe_name}.pth"))
            if is_main_process():
                print(f"  -> Saved best model (Val Acc: {val_acc:.2f}%"
                      f"{', EMA权重' if ema is not None else ''})")

    # ---- 测试 ----
    model_path = os.path.join(model_save_path, f"best_{safe_name}.pth")
    raw_model = model.module if hasattr(model, 'module') else model
    if os.path.exists(model_path):
        raw_model.load_state_dict(torch.load(model_path, map_location=device,
                                             weights_only=True))
        print(f"Loaded best model for testing: {model_path}")
    else:
        print(f"Warning: Best model not found at {model_path}, "
              f"using current model for testing")

    model.eval()
    all_preds, all_labels = [], []
    # TTA 与 train_model 同源同参数 —— 不复用会让方案 3 与方案 0/1/2 的
    # 测试口径不一致，对比就失真了（TTA 在本项目上大约值 +1~2 个点）。
    tta_cfg = tta_module.build_tta_config(dict(config.get('tta', {}) or {}))
    gray_norm = bool(config.get('augmentation', {}).get('gray_norm', False))
    tta_mean = ((0.485 + 0.456 + 0.406) / 3.0,) * 3 if gray_norm else tta_module.IMAGENET_MEAN
    tta_std = ((0.229 + 0.224 + 0.225) / 3.0,) * 3 if gray_norm else tta_module.IMAGENET_STD

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc='Testing',
                                   disable=not is_main_process()):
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
            _, preds = outputs.max(1)
            all_preds.append(preds)
            all_labels.append(labels)

    test_acc = precision = recall = f1 = 0.0
    if all_preds:
        preds_np = torch.cat(all_preds).cpu().numpy()
        labels_np = torch.cat(all_labels).cpu().numpy()
        if len(preds_np) > 0 and is_main_process():
            test_acc = 100.0 * (preds_np == labels_np).sum() / len(preds_np)
            precision, recall, f1, _ = precision_recall_fscore_support(
                labels_np, preds_np, average='weighted', zero_division=0)
            print(f"Test Acc: {test_acc:.2f}%, Best Val Acc: {best_val_acc:.2f}%, "
                  f"F1: {f1:.4f}")

    return {
        'model_name': model_name,
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'train_losses': train_losses,
        'train_accuracies': train_accs,
        'val_accuracies': val_accs,
        'supcon_pos_mode': supcon_pos_mode,
        'supcon_two_crop': two_crop,
        # label 模式下该值 ≈ 0 即实证「批次内同类共现罕见 → 正样本缺失」；
        # view 模式下应恒为 1.0（每个锚点恰有 1 个配对视图正样本）。
        'supcon_pos_rate': (sum(pos_rate_hist) / len(pos_rate_hist)
                            if pos_rate_hist else None),
    }
