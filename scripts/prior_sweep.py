"""
先验校正免重训扫参脚本
============================================================

用途
----
在**已有**的 best_*.pth 上直接评估"先验校正"能涨多少点，
**完全不需要重新训练**。原理见 training/prior.py 顶部文档。

为什么值得先跑这个
------------------
本项目存在严重的先验漂移：训练集每类补齐到 ≥15 张（近均匀），
而 val/test 是自然长尾，且 6650 个类里有 3203 个（48.2%）在 val/test
中一张图都没有。模型学的是 P_train(y|x)，评测要的是 P_test(y|x)，
给 logit 加上 τ·[log π_test − log π_train] 即可校正。

本脚本做的事
------------
1. 加载 best_{model}.pth，在 val / test 上各跑一次前向，把 logits 缓存成 .npz
   （第二次运行直接读缓存，秒级出结果）；
2. 在缓存的 logits 上网格搜索 (τ, eps)，输出 val / test 准确率表；
3. 按 **val 选最优**（不碰 test），报告对应的 test 准确率 —— 诚实协议。

用法
----
    # 扫描单个模型，用默认网格
    python scripts/prior_sweep.py --models MaxViT-T

    # 多个模型 + 自定义网格
    python scripts/prior_sweep.py --models MaxViT-T MaxViT-V4 \
        --taus 0 0.25 0.5 0.75 1.0 1.5 2.0 --eps 0.01 0.05 0.2

    # 关掉 TTA（更快，但数字与 result_*.json 不可直接比）
    python scripts/prior_sweep.py --models MaxViT-T --no-tta

    # 强制重算缓存
    python scripts/prior_sweep.py --models MaxViT-T --recompute

输出解读
--------
    tau=0.00 eps=-----   val 94.21  test 94.10   ← 基线（与 result_*.json 应一致）
    tau=1.00 eps=0.050   val 94.85  test 94.74   ← 若出现这一行，说明白赚 +0.64pt

以 val 最优那一行的 test 为准。若 val 最优出现在 tau=0，说明先验校正无效，
那就别用它，直接去做 384 分辨率。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.prior import (  # noqa: E402
    build_prior_bias, count_raw_images, load_class_names, simulate_split,
)
from training.train import get_safe_name  # noqa: E402
from training import tta as tta_module  # noqa: E402


# ============================================================
# 一、前向：把 logits 缓存下来
# ============================================================
@torch.no_grad()
def _forward_logits(model, loader, device, use_tta, tta_mean, tta_std,
                    scales, rotations, amp, desc):
    """返回 (logits[N, C] float32 on cpu, labels[N])。"""
    model.eval()
    outs, ys = [], []
    for inputs, labels in tqdm(loader, desc=desc, leave=False):
        inputs = inputs.to(device, non_blocking=True)
        if use_tta:
            out = tta_module.tta_predict(
                model, inputs, scales=scales, rotations=rotations,
                mean=tta_mean, std=tta_std, amp=amp, return_probs=False,
            )
        elif amp:
            with torch.autocast('cuda'):
                out = model(inputs)
        else:
            out = model(inputs)
        outs.append(out.float().cpu())
        ys.append(labels.cpu())
    return torch.cat(outs, 0), torch.cat(ys, 0)


def get_logits(model, model_name, config, loaders, device, use_tta,
               recompute=False):
    """带磁盘缓存的 logits 获取。缓存目录 output/results/_prior_cache/。"""
    cache_dir = os.path.join(config['output']['results_path'], '_prior_cache')
    os.makedirs(cache_dir, exist_ok=True)
    tag = 'tta' if use_tta else 'notta'
    cache_path = os.path.join(cache_dir, f'{get_safe_name(model_name)}_{tag}.npz')

    if os.path.exists(cache_path) and not recompute:
        z = np.load(cache_path)
        print(f"  ♻️  命中缓存 {cache_path}")
        return (torch.from_numpy(z['val_logits']), torch.from_numpy(z['val_labels']),
                torch.from_numpy(z['test_logits']), torch.from_numpy(z['test_labels']))

    gray_norm = bool(config.get('augmentation', {}).get('gray_norm', False))
    tta_mean = ((0.485 + 0.456 + 0.406) / 3.0,) * 3 if gray_norm else tta_module.IMAGENET_MEAN
    tta_std = ((0.229 + 0.224 + 0.225) / 3.0,) * 3 if gray_norm else tta_module.IMAGENET_STD
    tta_cfg = tta_module.build_tta_config(dict(config.get('tta', {}) or {}))
    amp = torch.cuda.is_available()

    val_loader, test_loader = loaders
    vl, vy = _forward_logits(model, val_loader, device, False, tta_mean, tta_std,
                             tta_cfg['scales'], tta_cfg['rotations'], amp, 'val')
    tl, ty = _forward_logits(model, test_loader, device, use_tta, tta_mean, tta_std,
                             tta_cfg['scales'], tta_cfg['rotations'], amp, 'test')

    np.savez_compressed(
        cache_path,
        val_logits=vl.numpy(), val_labels=vy.numpy(),
        test_logits=tl.numpy(), test_labels=ty.numpy(),
    )
    print(f"  💾 已缓存 {cache_path}")
    return vl, vy, tl, ty


# ============================================================
# 二、扫描
# ============================================================
def sweep(val_logits, val_labels, test_logits, test_labels,
          bias_table, grid):
    """
    bias_table: {(tau, eps): tensor}  预先算好的偏置
    grid      : [(tau, eps), ...]
    """
    rows = []
    for (tau, eps) in grid:
        bias = bias_table[(tau, eps)]
        if tau == 0.0:
            va = (val_logits.argmax(1) == val_labels).float().mean().item() * 100
            ta = (test_logits.argmax(1) == test_labels).float().mean().item() * 100
        else:
            va = ((val_logits + bias).argmax(1) == val_labels).float().mean().item() * 100
            ta = ((test_logits + bias).argmax(1) == test_labels).float().mean().item() * 100
        rows.append({'tau': tau, 'eps': eps, 'val': va, 'test': ta})
    return rows


def main():
    ap = argparse.ArgumentParser(description='先验校正免重训扫参')
    ap.add_argument('--models', nargs='+', required=True,
                    help='MODELS_CONFIG 里的模型名（用于取结构与权重文件名）')
    ap.add_argument('--taus', nargs='+', type=float,
                    default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
    ap.add_argument('--eps', nargs='+', type=float,
                    default=[0.01, 0.05, 0.2])
    ap.add_argument('--mode', default='raw', choices=['raw', 'eval', 'val'],
                    help="先验来源：raw=原始语料张数(默认,最稳) / eval=按划分规则推演的评测张数(更激进)")
    ap.add_argument('--no-tta', action='store_true', help='测试时不启用 TTA（更快）')
    ap.add_argument('--recompute', action='store_true', help='忽略缓存重算 logits')
    ap.add_argument('--device', default=None)
    args = ap.parse_args()

    from utils.config import get_config
    from data.dataset import get_dataloaders
    from training.benchmark import MODELS_CONFIG

    config = get_config()
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    processed_root = config['data']['processed_root']
    raw_root = config['data']['raw_root']
    class_names = load_class_names(processed_root)
    num_classes = len(class_names)

    # 先验（不同 tau/eps 各算一份，纯 CPU 计算，可忽略耗时）
    raw = count_raw_images(raw_root, class_names)
    n_train, n_val, n_test = simulate_split(raw)
    eval_counts = raw if args.mode == 'raw' else (
        n_val + n_test if args.mode == 'eval'
        else np.zeros(num_classes)  # mode='val' 走 build_prior_bias
    )

    grid = [(0.0, args.eps[0])] + [(t, e) for t in args.taus if t != 0.0
                                   for e in args.eps]
    bias_table = {}
    for (tau, eps) in grid:
        if tau == 0.0:
            bias_table[(tau, eps)] = torch.zeros(num_classes)
        elif args.mode == 'val':
            from training.prior import build_prior_bias
            bias_table[(tau, eps)] = build_prior_bias(
                processed_root, raw_root, tau=tau, mode='val', eps_count=eps)
        else:
            from training.prior import prior_bias
            bias_table[(tau, eps)] = prior_bias(n_train, eval_counts,
                                                tau=tau, eps_count=eps)

    print(f"\n类别数 {num_classes} | 划分推演 train={int(n_train.sum())} "
          f"val={int(n_val.sum())} test={int(n_test.sum())}")
    print(f"零测试样本的类: {int((n_test == 0).sum())} "
          f"({100 * (n_test == 0).mean():.1f}%)")
    b = bias_table[(1.0, args.eps[0])]
    print(f"τ=1, eps={args.eps[0]} 时偏置范围 [{b.min():.3f}, {b.max():.3f}]\n")

    _, val_loader, test_loader, nc = get_dataloaders(config)
    if nc != num_classes:
        raise ValueError(f"DataLoader 类数 {nc} 与 class_mapping 的 {num_classes} 不一致")
    loaders = (val_loader, test_loader)

    summary = {}
    for model_name in args.models:
        if model_name not in MODELS_CONFIG:
            print(f"⚠️ 未知模型 {model_name}，跳过")
            continue
        cfg = MODELS_CONFIG[model_name]
        print(f"\n{'=' * 66}\n{model_name}\n{'=' * 66}")

        ckpt = os.path.join(config['output']['model_save_path'],
                            f'best_{get_safe_name(model_name)}.pth')
        model = cfg['class'](nc, config=dict(cfg.get('config', {}) or {}))
        if not os.path.exists(ckpt):
            print(f"  ⚠️ 找不到权重 {ckpt}，跳过（该模型需要先训练）")
            continue
        model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
        model.to(device)

        vl, vy, tl, ty = get_logits(model, model_name, config, loaders, device,
                                    use_tta=not args.no_tta, recompute=args.recompute)

        rows = sweep(vl, vy, tl, ty, bias_table, grid)
        base = rows[0]
        print(f"  {'tau':>6} {'eps':>7} {'val%':>8} {'test%':>8} {'Δtest':>8}")
        print(f"  {'-' * 40}")
        for r in rows:
            eps_s = '—' if r['tau'] == 0 else f"{r['eps']:.3f}"
            print(f"  {r['tau']:>6.2f} {eps_s:>7} {r['val']:>8.2f} "
                  f"{r['test']:>8.2f} {r['test'] - base['test']:>+8.2f}")

        best = max(rows, key=lambda r: r['val'])
        print(f"\n  ✅ 按 val 选最优: tau={best['tau']}, eps={best['eps']} "
              f"→ val {best['val']:.2f}% / test {best['test']:.2f}% "
              f"（基线 test {base['test']:.2f}%，Δ {best['test'] - base['test']:+.2f}pt）")
        summary[model_name] = {'baseline_test': base['test'], **best,
                               'delta_test': best['test'] - base['test']}

    if summary:
        out = os.path.join(config['output']['results_path'], 'prior_sweep.json')
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\n📄 汇总已写入 {out}")


if __name__ == '__main__':
    main()
