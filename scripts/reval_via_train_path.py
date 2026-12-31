# -*- coding: utf-8 -*-
"""
scripts/reval_via_train_path.py
===============================
确认性复评的**训练侧路径复现器**（只读，不写任何训练产物、不改模型定义）。

要解决什么问题
--------------
同一份 checkpoint，两条评测路径给出的测试准确率相差约 16 个百分点：

    训练记录路径（training/train.py 的 test 段）       -> 74.34%（s0_base）
    独立复评路径（scripts/reval_closed_set.py，CPU）   -> 90.56%（开放集）

已逐一排除 TTA、AMP(fp16)、eval 模式、先验偏置、数据加载器与权重装载等原因，
但**此前只在本地 CPU 上跑过独立复评，从未在 GPU 机上用与训练完全相同的数据
副本和推理栈跑过**。因此差异究竟来自「机器 / 数据副本」还是「评测代码路径」，
目前无法判定。本脚本把训练侧路径单独抽出来，使之能在 GPU 机上零训练复现，
从而把判定变成一个 5 分钟的实验：

    复现器给出 ~74  -> 差异在**评测代码路径**，且与机器无关，可用 --compare
                       逐样本比对定位到具体分支；
    复现器给出 ~90  -> 训练期的 74 源于当时的**数据副本 / 权重状态**，
                       表 3 应采用独立复评口径（90 系）。

与 training/train.py 的对齐关系
-------------------------------
逐行复刻 train.py 测试段的推理封装（同一份 config['tta']、同一套
tta_mean/tta_std、同一个 tta_predict 调用签名、可选 prior_bias、可选 autocast），
但**模型构造与权重装载走 probe_common**，与 reval_closed_set.py 同源。
于是两条路径只差「推理封装」这一层，比较是干净的。

用法（GPU 机，项目根目录）
--------------------------
    # 1) 训练侧路径（与训练记录同口径：TTA 9 视图 + prior_bias）
    python scripts/reval_via_train_path.py \
        --ckpt output/void_class_results/models/best_maxvit_t_s0_base_.pth \
        --model maxvit_t --scheme 0 --tag s0_base_trainpath \
        --tta 1 --prior-bias 1

    # 2) 与独立复评路径逐样本比对（--tta 需与对照方一致才可比）
    python scripts/reval_via_train_path.py ... --compare \
        output/void_class_results/probe/closed_set_s0_base.json

    # 3) 冒烟（只跑 2 个 batch，几分钟内出数）
    python scripts/reval_via_train_path.py ... --max-batches 2

输出 JSON：output/void_class_results/probe/trainpath_<tag>.json
字段与 reval_closed_set.py 对齐（pred_open / pred_closed / labels），
因此可直接喂给 scripts/paired_mcnemar.py。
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
                          void_index_set, resolve_processed_root,
                          build_eval_loaders)
from utils.config import get_config                                          # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def parse_args():
    ap = argparse.ArgumentParser(
        description="只读复现：训练侧推理路径（确认性复评的判别对照）")
    ap.add_argument("--ckpt", default=None,
                    help="checkpoint 路径；--compare-only 模式下不需要")
    ap.add_argument("--model", choices=["fusion", "maxvit_t"], default="maxvit_t")
    ap.add_argument("--scheme", type=int, default=0, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--tag", default="trainpath")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--tta", type=int, default=1,
                    help="1=按 config['tta'] 走 9 视图（与训练记录同口径）")
    ap.add_argument("--prior-bias", type=int, default=0,
                    help="1=叠加 train.py 的 prior_bias（与训练记录同口径）")
    ap.add_argument("--amp", type=int, default=-1,
                    help="-1=自动（cuda 时开 fp16 autocast）0/1=强制")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--dump-predictions", type=int, default=1)
    ap.add_argument("--compare", default=None,
                    help="另一个复评 JSON（如 closed_set_<tag>.json），"
                         "做逐样本预测比对")
    ap.add_argument("--compare-only", default=None,
                    help="只做比对：读取已产出的 trainpath_<tag>.json 与该文件比对，"
                         "跳过全部推理（秒级出结果）")
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def do_compare(pred_a, n_a, other_path, probe_dir):
    """逐样本比对两条路径的预测。"""
    p = other_path
    if not os.path.isabs(p) and not os.path.sep in p:
        p = os.path.join(probe_dir, p)
    if not p.endswith(".json"):
        p += ".json"
    if not os.path.exists(p):
        print(f"⚠️ 比对对象不存在: {p}")
        return
    with open(p, encoding="utf-8") as fh:
        other = json.load(fh)
    key = "pred_closed" if "pred_closed" in other else "pred"
    if key not in other:
        print(f"⚠️ {p} 中没有逐样本预测字段（需要 pred_closed 或 pred）")
        return
    b = torch.as_tensor(other[key][:n_a])
    a = pred_a[:len(b)]
    same = a.eq(b)
    print(f"比对对象: {p}（键 {key}）")
    print(f" 样本数: 本路径 {n_a} / 对照 {len(other[key])} | 比对 {len(b)}")
    print(f" 逐样本一致率 = {float(same.float().mean())*100:.2f}%"
          f"（{int(same.sum())}/{len(b)}）")
    idx = (~same).nonzero(as_tuple=True)[0][:10].tolist()
    if idx:
        print(f" 不一致样例（前 10，形如 [样本下标, 本路径预测, 对照预测]）: "
              f"{[(i, int(a[i]), int(b[i])) for i in idx]}")


def main():
    args = parse_args()

    # ---- 只比对模式（跳过推理，秒级） ----
    if args.compare_only:
        probe_dir = os.path.join(_ROOT, "output", "void_class_results", "probe")
        mine = os.path.join(probe_dir, f"trainpath_{args.tag}.json")
        if not os.path.exists(mine):
            raise SystemExit(f"未找到已产出的 {mine}，请先跑一次本脚本（去掉 --compare-only）")
        with open(mine, encoding="utf-8") as fh:
            d = json.load(fh)
        key = "pred_closed" if d.get("pred_closed") else "pred_open"
        do_compare(torch.as_tensor(d[key]), int(d["n_test"]),
                   args.compare_only, probe_dir)
        return

    if not args.ckpt:
        raise SystemExit("--ckpt 为必填（仅 --compare-only 模式可省略）")

    cfg = get_config()
    root = resolve_processed_root(cfg, args.data_root)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"数据根: {root}")
    print(f"设备  : {device}")

    space = "full" if args.scheme in (0, 1, 2) else (
        "reordered" if args.scheme == 3 else "eval_only")
    c2i, info = label_space(root, space)[:2]
    n_classes = info["n_total"] if space == "full" else (
        info["n_eval"] if space == "reordered" else info["n_total"])
    print(f"标签空间: {space} | head classes = {n_classes} "
          f"| eval={info['n_eval']} void={info.get('n_void', 0)}")

    eval_mask = None
    if args.scheme in (1, 2):
        from training.void_class import build_eval_mask, split_eval_void, load_full_mapping
        eval_names, _ = split_eval_void(root, load_full_mapping(root))
        eval_mask = build_eval_mask(c2i, eval_names, n_total=n_classes)

    model = build_eval_model(args.model, n_classes, scheme=args.scheme,
                             eval_mask=eval_mask)
    model = model.to(device)
    missing, unexpected = load_ckpt(model, args.ckpt, device, strict=False)
    print(f"权重装载: missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print(f"  ⚠️ missing 示例: {missing[:4]}")
    if unexpected:
        print(f"  ⚠️ unexpected 示例: {unexpected[:4]}")
    model.eval()

    image_size = int(args.img_size or cfg['augmentation']['train']['image_size'])
    _, test_loader = build_eval_loaders(cfg, c2i, image_size,
                                        args.batch_size, root=root)

    # ---------- 与 training/train.py 测试段同源的推理封装 ----------
    from training import tta as tta_module
    tta_cfg = tta_module.build_tta_config(dict(cfg.get('tta', {}) or {}))
    use_tta = bool(args.tta) and tta_cfg['enabled']
    gray_norm = bool(cfg.get('augmentation', {}).get('gray_norm', False))
    tta_mean = ((0.485 + 0.456 + 0.406) / 3.0,) * 3 if gray_norm else tta_module.IMAGENET_MEAN
    tta_std = ((0.229 + 0.224 + 0.225) / 3.0,) * 3 if gray_norm else tta_module.IMAGENET_STD
    print(f"TTA: {'开' if use_tta else '关'} | scales={tta_cfg['scales']} "
          f"rotations={tta_cfg['rotations']} probs={tta_cfg['probs']}")

    use_amp = (device.type == 'cuda') if args.amp < 0 else bool(args.amp)
    print(f"AMP autocast: {'开' if use_amp else '关'}")

    prior_bias = None
    if args.prior_bias:
        try:
            from training.train import _build_prior_bias
            prior_bias = _build_prior_bias(cfg, None, n_classes, device)
            print(f"prior_bias: {'已叠加' if prior_bias is not None else '为 None（未生效）'}")
        except Exception as exc:                                   # 只读脚本，失败不中断
            print(f"⚠️ prior_bias 构造失败（忽略）: {type(exc).__name__}: {exc}")

    def _apply_bias(out):
        if prior_bias is None:
            return out
        if tta_cfg['probs']:
            return torch.log(out.clamp_min(1e-8)) + prior_bias
        return out + prior_bias

    all_logits, all_labels = [], []
    with torch.no_grad():
        for bi, (inputs, labels) in enumerate(tqdm(test_loader, desc="train-path")):
            if args.max_batches and bi >= args.max_batches:
                break
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if use_tta:
                logits = tta_module.tta_predict(
                    model, inputs, scales=tta_cfg['scales'],
                    rotations=tta_cfg['rotations'], mean=tta_mean, std=tta_std,
                    amp=use_amp, return_probs=tta_cfg['probs'])
            elif use_amp:
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    logits = model(inputs)
            else:
                logits = model(inputs)
            logits = _apply_bias(logits)
            all_logits.append(logits.float().cpu())
            all_labels.append(labels.cpu())

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    n = labels.numel()
    print(f"测试样本: {n}")

    # ---------- 两口径（scheme 3/4 无 void，两者相同） ----------
    if space == "full":
        void_idx = void_index_set(c2i, label_space(root, space)[3])
        allowed = torch.ones(n_classes, dtype=torch.bool)
        for i in void_idx:
            allowed[i] = False
        neg = torch.finfo(logits.dtype).min
        closed_logits = logits.masked_fill(~allowed.view(1, -1), neg)
        pred_open = logits.argmax(1)
        pred_closed = closed_logits.argmax(1)
        acc_open = float(pred_open.eq(labels).float().mean())
        acc_closed = float(pred_closed.eq(labels).float().mean())
    else:
        pred_open = pred_closed = logits.argmax(1)
        acc_open = acc_closed = float(pred_closed.eq(labels).float().mean())

    from sklearn.metrics import precision_recall_fscore_support
    _, _, f1, _ = precision_recall_fscore_support(
        labels.numpy(), pred_closed.numpy(), average="weighted", zero_division=0)

    out = {
        "tag": args.tag, "model": args.model, "ckpt": args.ckpt,
        "scheme": args.scheme, "space": space, "head_classes": n_classes,
        "n_test": int(n), "tta": bool(use_tta), "amp": bool(use_amp),
        "prior_bias": bool(prior_bias is not None),
        "open_set_accuracy": 100. * acc_open,
        "closed_set_accuracy": 100. * acc_closed,
        "weighted_f1": float(f1),
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    if args.dump_predictions:
        out["pred_open"] = pred_open.tolist()
        out["pred_closed"] = pred_closed.tolist()
        out["labels"] = labels.tolist()

    out_dir = args.out or os.path.join(
        _ROOT, "output", "void_class_results", "probe")
    os.makedirs(out_dir, exist_ok=True)
    fpath = os.path.join(out_dir, f"trainpath_{args.tag}.json")
    with open(fpath, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    print("=" * 66)
    print(f" 开放集准确率  A_open   = {100.*acc_open:.2f}%")
    print(f" 闭集准确率    B_closed = {100.*acc_closed:.2f}%")
    print(f" 加权 F1                = {f1:.4f}")
    print(f" 产物: {fpath}")
    print("=" * 66)

    # ---------- 可选：与独立复评路径逐样本比对 ----------
    if args.compare:
        do_compare(pred_closed, n, args.compare, out_dir)


if __name__ == "__main__":
    main()
