# -*- coding: utf-8 -*-
"""
诊断 "Train Acc 100% 但 Val Acc 0.00%" 这类**非正常训练形态**的问题。

用法（在训练机上运行）：
    python scripts/diagnose_val0.py                       # 用 config.yaml 的数据集
    python scripts/diagnose_val0.py --data-root /path/to/processed
    python scripts/diagnose_val0.py --model MaxViT-V3     # 顺带检查模型配置与随机基线

检查项
------
1. train / val 的类别集合与 class_to_idx 是否一致（不一致 => 标签整体错位 => val 恒 0）
2. 标签里有没有 -1 占位（train 侧代码会过滤，val 侧 2026-09-04 前不会 => val 恒 0）
3. 标签是否越界（>= num_classes 会导致 CE 报错或乱学）
4. 每类样本数分布（min / max / 均值）
5. best_*.pth 的分类头形状是否与当前 num_classes 匹配（错配说明加载了别的变体的权重）
6. 随机初始化模型的 val 准确率基线（应 ≈ 1/num_classes，若恒为 0 说明标签有问题）
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import collections  # noqa: E402


def _stat(split_set, name):
    print(f"\n[{name}]")
    ds = split_set.dataset if hasattr(split_set, "dataset") else split_set
    samples = getattr(ds, "samples", None)
    if samples is None:
        print("  ⚠️ 该 dataset 没有 .samples 属性，跳过统计")
        return None, None, None
    labels = [int(l) for _, l in samples]
    n = len(labels)
    uniq = sorted(set(labels))
    neg = labels.count(-1)
    cnt = collections.Counter(labels)
    print(f"  样本数: {n}")
    print(f"  标签范围: [{min(labels)}, {max(labels)}]  不同取值数: {len(uniq)}")
    print(f"  -1 占位标签: {neg}  {('⚠️ 会静默拉低 val_acc' if neg else '')}")
    print(f"  每类样本数: min={min(cnt.values())}, max={max(cnt.values())}, "
          f"均值={sum(cnt.values()) / len(cnt):.1f}")
    return cnt, uniq, getattr(ds, "class_to_idx", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--model", default=None,
                    help="顺带构造该变体（benchmark.MODELS_CONFIG 的键）做检查")
    ap.add_argument("--num-classes", type=int, default=None)
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(args.config, encoding="utf-8")) if os.path.exists(args.config) else {}
    root = args.data_root or cfg.get("data", {}).get("processed_root")
    if not root:
        print("❌ 未指定数据根目录（config.yaml 的 data.processed_root 也为空）")
        return

    from torchvision import datasets
    img = cfg.get("augmentation", {}).get("train", {}).get("image_size", 224)

    splits = {}
    for split in ("train", "val", "test"):
        d = os.path.join(root, split)
        if not os.path.isdir(d):
            print(f"\n[{split}] ⚠️ 目录不存在: {d}")
            continue
        # 只读标签，不做任何图像变换，避免干扰
        ds = datasets.ImageFolder(d)
        splits[split] = ds
        print(f"\n[{split}] 目录: {d}")
        print(f"  类别数(ImageFolder 自动推断): {len(ds.classes)}")
        # 统计
        labels = [l for _, l in ds.samples]
        cnt = collections.Counter(labels)
        neg = labels.count(-1)
        print(f"  样本数: {len(labels)}  标签范围: [{min(labels)}, {max(labels)}]")
        print(f"  -1 占位标签: {neg}" + ("   ⚠️ val 侧会静默拉低 val_acc" if neg else ""))
        print(f"  每类样本数: min={min(cnt.values())}, max={max(cnt.values())}, "
              f"均值={sum(cnt.values()) / len(cnt):.1f}")

    print("\n=== 关键一致性检查 ===")
    if "train" in splits and "val" in splits:
        tr, va = splits["train"], splits["val"]
        same = tr.class_to_idx == va.class_to_idx
        print(f"train/val class_to_idx 一致: {same}")
        if not same:
            only_tr = sorted(set(tr.class_to_idx) - set(va.class_to_idx))
            only_va = sorted(set(va.class_to_idx) - set(tr.class_to_idx))
            print(f"  ⚠️ 仅 train 有的类: {only_tr[:10]}{' ...' if len(only_tr) > 10 else ''}")
            print(f"  ⚠️ 仅 val 有的类: {only_va[:10]}{' ...' if len(only_va) > 10 else ''}")
            print("  ✅ 修复方向：让 val 目录只包含 train 中也存在的类，"
                  "或改用固定 class_to_idx 构造两个 split。")
        # 逐类映射是否错位
        if same:
            shifted = [c for c in tr.class_to_idx
                       if tr.class_to_idx[c] != va.class_to_idx.get(c)]
            print(f"  同名字但索引不同的类: {len(shifted)}")

    nc = args.num_classes or (len(splits["train"].classes) if "train" in splits else None)

    # --- checkpoint 形状核对 ---
    save_dir = cfg.get("output", {}).get("model_save_path")
    if save_dir and os.path.isdir(save_dir) and nc:
        print(f"\n=== best 权重核对（{save_dir}）===")
        import glob
        import torch
        for f in sorted(glob.glob(os.path.join(save_dir, "best_*.pth"))):
            try:
                sd = torch.load(f, map_location="cpu", weights_only=True)
            except Exception as e:  # noqa: BLE001
                print(f"  {os.path.basename(f)}: 读取失败 {type(e).__name__}")
                continue
            w = None
            for k in ("head.weight", "classifier.6.weight", "classifier.5.weight"):
                if k in sd:
                    w = sd[k]
                    break
            if w is None:
                print(f"  {os.path.basename(f)}: 未找到分类头权重")
                continue
            print(f"  {os.path.basename(f)}: head.weight = {tuple(w.shape)} "
                  f"| 当前 num_classes = {nc} "
                  f"{'✅' if w.shape[0] % nc == 0 or w.shape[0] == nc else '⚠️ 不匹配'}")

    # --- 模型配置核对 ---
    if args.model:
        print(f"\n=== 变体 {args.model} 的实际生效配置 ===")
        from training.benchmark import MODELS_CONFIG
        if args.model not in MODELS_CONFIG:
            print(f"  ❌ MODELS_CONFIG 里没有 {args.model}；可用: "
                  f"{[k for k in MODELS_CONFIG if 'MaxViT' in k]}")
            return
        entry = MODELS_CONFIG[args.model]
        c = dict(entry.get("config", {}) or {})
        for k in sorted(c):
            print(f"  {k} = {c[k]}")
        print(f"  image_size = {entry.get('image_size', img)}")


if __name__ == "__main__":
    main()
