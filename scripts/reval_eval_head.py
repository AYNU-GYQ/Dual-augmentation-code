# -*- coding: utf-8 -*-
"""
scripts/reval_eval_head.py
==========================
只读复评脚本（**不写任何训练产物、不改动模型定义**），专门处理
「分类头已收缩到 n_eval 维」的 checkpoint（论文表 3 的 D–G 行，scheme 3/4）。

为什么需要单独一个脚本
----------------------
reval_closed_set.py 只认 6,650 维 head + full 标签空间；
而本文方法（scheme 3）的 head 是 3,447 维、标签空间为 reordered，
两者混用会导致权重 shape 不匹配而静默 strict=False 通过、结果失真。
本脚本用 reordered 空间 + 同构造路径（probe_common.build_eval_model）评测，
顺带产出：

  * 闭集测试准确率（head 只覆盖可评测类，argmax 天然落在 E 上）
  * 加权精确率 / 召回 / F1
  * 逐类准确率（供 §4.7 表 6 分层）
  * 逐样本预测（供 §4.10 的 McNemar 配对检验）

用法
----
    python scripts/reval_eval_head.py ^
        --ckpt <best_maxvit_t_s3_sc05_.pth> --model maxvit_t --tag s3_sc05_single

输出 JSON：output/void_class_results/probe/evalhead_<tag>.json
"""
import os
import sys
import json
import argparse
import datetime

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_common import (build_eval_model, load_ckpt, label_space,          # noqa: E402
                          build_eval_loaders, resolve_processed_root)
from utils.config import get_config                                          # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def _count_train_images(root, eval_names, c2i):
    """每类的训练图像数（增广后口径），只读目录名数量。"""
    tr = os.path.join(root, "train")
    out = {}
    if not os.path.isdir(tr):
        return out
    for i, name in enumerate(eval_names):
        d = os.path.join(tr, name)
        out[c2i[name]] = len(os.listdir(d)) if os.path.isdir(d) else 0
    return out


def _remap_legacy_classifier_keys(state_dict):
    """
    旧版（_MaxViTHeadWithProj 重构之前）scheme 3 checkpoint 的键名兼容重映射。

    背景（2026-10-27 实测踩坑）：远端早期跑的 E 行（--supcon-pos label）用的是
    重构前的模型代码，分类头挂在原生 torchvision MaxViT 的 classifier Sequential
    下（键形如 backbone.classifier.5.mlp.8.weight，无 proj 键）；重构后
    SupConMaxViTClassifier 把「pre + head + proj」捆束挂到 backbone.classifier 下
    （键形如 backbone.classifier.head.mlp.8.weight）。reval 用新结构 + strict=False
    装载旧 ckpt 时，分类头被静默丢弃 → 随机头 → 准确率崩到 1.59%。

    重映射规则（已用真实 E/F 权重逐键验证：形状零冲突，仅差 eval 不需要的 proj）：
        backbone.classifier.{0..4}.*  →  backbone.classifier.pre.{0..4}.*
        backbone.classifier.5.*       →  backbone.classifier.head.*
    """
    out = {}
    n_remap = 0
    for k, v in state_dict.items():
        if k.startswith("backbone.classifier."):
            suffix = k[len("backbone.classifier."):]
            first = suffix.split(".", 1)[0]
            if first.isdigit() and int(first) <= 4:
                out["backbone.classifier.pre." + suffix] = v
                n_remap += 1
                continue
            if first == "5":
                rest = suffix.split(".", 1)[1] if "." in suffix else ""
                out["backbone.classifier.head." + rest] = v
                n_remap += 1
                continue
        out[k] = v
    return out, n_remap


def parse_args():
    ap = argparse.ArgumentParser(description="只读复评：n_eval 维分类头（scheme 3/4）")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", choices=["fusion", "maxvit_t"], default="maxvit_t")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--dump-predictions", type=int, default=1)
    ap.add_argument("--scheme", type=int, default=3, choices=[3, 4])
    ap.add_argument("--class-map", default=None,
                    help="可选：传入 run_table7 导出的 class_map_t7_<tag>.json，"
                         "复评将**原样复用**训练期实际使用的类别→索引映射，"
                         "避免与复评侧的『重推导』顺序错位（表 7 FFD/Orc-Bert "
                         "曾因该错位跌到随机水平）。不传则行为完全不变。")
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = get_config()
    root = resolve_processed_root(cfg, args.data_root)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.class_map:
        # 候选①消费端：复用 run_table7 导出的训练期类别映射，与复评侧的任何
        # 「重推导」差异彻底解耦（默认不传 --class-map 时，以下 else 分支的
        # 行为与本改动前完全一致，故不触及既有 12 组 run_v2 复评的复现性）。
        with open(args.class_map, "r", encoding="utf-8") as _f:
            cmap = json.load(_f)
        c2i = {str(k): int(v) for k, v in cmap["class_to_idx"].items()}
        eval_names = [str(n) for n in cmap["eval_names"]]
        void_names = [str(n) for n in cmap.get("void_names", [])]
        scheme = int(cmap["scheme"])
        n_classes = int(cmap["head_classes"])
        space = cmap.get("space", "reordered" if scheme == 3 else "eval_only")
        print(f"[class-map] 复用训练期导出映射: {args.class_map}")
        print(f"  scheme={scheme} | head classes={n_classes} | "
              f"eval={len(eval_names)} void={len(void_names)} | space={space}")
    else:
        space = "reordered" if args.scheme == 3 else "eval_only"
        c2i, info, eval_names, void_names = label_space(root, space)
        n_classes = info["n_eval"] if space == "reordered" else info["n_total"]
        scheme = args.scheme
        print(f"标签空间: {space} | head classes = {n_classes} "
              f"| eval={info['n_eval']} void={info.get('n_void', 0)}")
    print(f"数据根: {root}")

    model = build_eval_model(args.model, n_classes, scheme=scheme,
                             supcon_pos="view",
                             supcon_void_neg=1 if scheme == 3 else 0)
    model = model.to(device)
    raw_sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if not isinstance(raw_sd, dict) or "state_dict" in raw_sd or "model_state_dict" in raw_sd:
        raw_sd = (raw_sd.get("model_state_dict") or raw_sd.get("state_dict")
                  if isinstance(raw_sd, dict) else raw_sd)
    # ⚠️ 重映射只在 scheme 3 执行。背景（2026-11-02 根因排查）：
    #   _remap_legacy_classifier_keys 把 `backbone.classifier.{0..4}.*`→pre、
    #   `backbone.classifier.5.*`→head。这是为 scheme 3 的「旧版」ckpt（分类头
    #   仍是原生 torchvision Sequential）准备的；但 **scheme 4 的模型
    #   EvalMaskedMaxViT 本就保留原生 backbone.classifier.{0..5}.* 结构**，
    #   若在此对它做重映射，键名全被改成 pre/head（模型里不存在）→ 被 filtered
    #   过滤丢弃 → 分类头静默变随机初始化 → 复评跌到 0.04%（预测挤在少数类）。
    #   FFD / Orc-Bert / D 行（均为 scheme 4 单骨干）正是被这一处拖垮。
    #   故 scheme 4 及其它使用原生分类头的方案严禁在此重映射。
    if scheme == 3:
        legacy_sd, n_remap = _remap_legacy_classifier_keys(raw_sd)
        if n_remap:
            print(f"[legacy-ckpt] 检测到旧版分类头键名，已重映射 {n_remap} 个键"
                  f"（classifier.0-4→pre，classifier.5→head）")
    else:
        legacy_sd, n_remap = raw_sd, 0
    # 手工装载重映射后的权重（load_ckpt 只认路径，这里需要对键名先做变换）
    model_keys = set(model.state_dict().keys())
    filtered = {k: v for k, v in legacy_sd.items() if k in model_keys}
    incompatible = model.load_state_dict(filtered, strict=False)
    missing, unexpected = incompatible.missing_keys, incompatible.unexpected_keys
    dropped = [k for k in legacy_sd if k not in model_keys]
    print(f"权重装载: missing={len(missing)} unexpected={len(unexpected)} "
          f"(ckpt 中被丢弃 {len(dropped)} 键: {dropped[:4]})")

    # ---- 装载完整性门禁（2026-11-02 加固）----
    # 原门禁**只查分类头**：主干若整体未装载（典型原因：ckpt 键带 "module." 前缀、
    # 或结构与 ckpt 不匹配）会被静默放行，产出「随机主干」的垃圾数字 —— 表 7 的
    # FFD / Orc-Bert 两行复评 0.03%、且预测挤在少数类，正是该症状。此处按前缀
    # 分别统计装载率并设硬门禁，让坏跑直接中止，而不是吐出一个看似正常的准确率。
    def _prefix_of(k):
        if k.startswith("backbone.classifier."):
            return "classifier"
        if k.startswith("backbone."):
            return "backbone"
        if k.startswith("classifier."):
            return "classifier"
        return k.split(".", 1)[0]

    stat = {}
    for k in missing:
        stat[_prefix_of(k)] = stat.get(_prefix_of(k), 0) + 1
    n_model = len(model_keys)
    n_loaded = n_model - len(missing)
    print(f"  装载率: {n_loaded}/{n_model} 键 "
          f"({n_loaded / max(n_model, 1) * 100:.1f}%)")
    if stat:
        print(f"  missing 分布(按前缀): {stat}")

    bb_missing = stat.get("backbone", 0)
    if bb_missing:
        raise RuntimeError(
            f"❌ 主干权重有 {bb_missing} 个键未装载 —— 继续评测只会产出随机主干的"
            f"数字，已中止。请检查 ckpt 键名前缀（是否带 'module.'）与模型结构是否"
            f"匹配。missing 示例: "
            f"{[k for k in missing if _prefix_of(k) == 'backbone'][:4]}")

    # 硬门禁：分类头必须装载成功，否则后续一切数字都是随机头的输出。
    # 检测覆盖所有分类头键形态（方案无关）：
    #   * 融合 / 单骨干原生：classifier.* / backbone.classifier.{0..5}.*
    #   * scheme 3 重构后：backbone.classifier.head.* / .pre.* / .proj.*
    head_missing = [k for k in missing
                    if ".classifier." in k or k.startswith("classifier.")]
    if head_missing:
        raise RuntimeError(
            f"❌ 分类头权重未装载成功（{len(head_missing)} 键 missing，示例 "
            f"{head_missing[:4]}）——继续评测只会产出随机头数字，已中止。"
            f"请检查 ckpt 键名与模型结构是否匹配。")

    # 分类头数值统计：训练过的头与随机初始化的头在 std 上可区分，留作现场证据
    for k, v in model.state_dict().items():
        if k.endswith("classifier.head.weight") or k.endswith("head.weight"):
            print(f"  分类头 {k}: shape={tuple(v.shape)} "
                  f"mean={float(v.mean()):.5f} std={float(v.std()):.5f}")
            break

    if missing:
        print(f"  ⚠️ missing 示例: {missing[:4]}")
    if unexpected:
        print(f"  ⚠️ unexpected 示例: {unexpected[:4]}")
    model.eval()

    _, test_loader = build_eval_loaders(cfg, c2i, args.img_size,
                                        args.batch_size, root=root)

    all_logits, all_labels = [], []
    with torch.no_grad():
        for bi, (inputs, labels) in enumerate(tqdm(test_loader, desc="reval-head")):
            if args.max_batches and bi >= args.max_batches:
                break
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            out = model(inputs)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            all_logits.append(logits.float().cpu())
            all_labels.append(labels.cpu())

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    n = labels.numel()
    pred = logits.argmax(1)
    correct = pred.eq(labels)
    acc = float(correct.float().mean())

    from sklearn.metrics import precision_recall_fscore_support
    p, r, f1, _ = precision_recall_fscore_support(
        labels.numpy(), pred.numpy(), average="weighted", zero_division=0)

    # 逐类准确率
    train_counts = _count_train_images(root, eval_names, c2i)
    per_class = {}
    for name in eval_names:
        c = c2i.get(name)
        if c is None:
            continue
        m = labels.eq(c)
        k = int(m.sum())
        if k == 0:
            continue
        per_class[int(c)] = {
            "name": name,
            "n_test": k,
            "acc": float(pred[m].eq(labels[m]).float().mean()),
            "n_train": int(train_counts.get(c, 0)),
        }

    bins = [(15, 19), (20, 24), (25, 49), (50, 10 ** 9)]
    bin_names = ["15–19", "20–24", "25–49", "≥50"]
    strata = {}
    for (lo, hi), bname in zip(bins, bin_names):
        tot, hit, ncls = 0, 0, 0
        for c, rec in per_class.items():
            if lo <= rec["n_train"] <= hi:
                tot += rec["n_test"]
                hit += rec["acc"] * rec["n_test"]
                ncls += 1
        strata[bname] = {"classes": ncls, "samples": tot,
                         "acc": (100. * hit / tot) if tot else None}

    out = {
        "tag": args.tag, "model": args.model, "ckpt": args.ckpt,
        "space": space, "head_classes": n_classes, "scheme": scheme,
        "class_map": args.class_map,
        "n_test": int(n),
        "test_accuracy": 100. * acc,
        "precision": float(p), "recall": float(r), "f1_weighted": float(f1),
        "strata_by_train_count": strata,
        "per_class": per_class,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    if args.dump_predictions:
        out["pred"] = pred.tolist()
        out["labels"] = labels.tolist()

    out_dir = args.out or os.path.join(_ROOT, "output", "void_class_results", "probe")
    os.makedirs(out_dir, exist_ok=True)
    fpath = os.path.join(out_dir, f"evalhead_{args.tag}.json")
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=" * 66)
    print(f" 闭集测试准确率 = {100.*acc:.2f}%    n={n}")
    print(f" 加权精确率/召回/F1 = {p:.4f} / {r:.4f} / {f1:.4f}")
    print("-" * 66)
    for b, rec in strata.items():
        print(f" 每类训练图 {b:>6} | 类数 {rec['classes']:>4} | 样本 {rec['samples']:>6} | 闭集 " +
              (f"{rec['acc']:.2f}%" if rec['acc'] is not None else "n/a"))
    print(f" ✅ 已写出 {fpath}")


if __name__ == "__main__":
    main()
