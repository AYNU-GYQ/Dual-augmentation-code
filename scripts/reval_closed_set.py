"""
scripts/reval_closed_set.py
===========================
**零训练成本**的只读复评脚本 —— 论文表 3 的 B 行，以及 §4.7 表 6 的逐类统计。

做什么
------
拿一个已经训好的 6,650 类 checkpoint（例如方案 0 基线的 best_*.pth），
在测试集上跑一遍前向，同时按两种口径取 argmax：

    开放集口径：argmax over 全部 6,650 类
    闭集口径  ：argmax over 3,447 个可评测类（把 void 类 logits 压到 dtype 最小值）

直接产出论文需要的四个数字：
    1. 开放集准确率 A_open
    2. 闭集准确率  B_closed
    3. Δ_protocol = B_closed − A_open            （命题 1 的实测值）
    4. open_argmax_in_void_rate = 开放集 argmax 落入 V 的样本比例
       —— 这是协议增益的**上界**，也是本文最便宜、最该先拿到的数字

另外导出：
    * 逐类准确率（供 §4.7 表 6 按每类训练样本数分层）
    * 逐样本预测（供 §4.10 的 McNemar 配对检验）

用法
----
    python scripts/reval_closed_set.py ^
        --ckpt output/void_class_results/models/best_maxvit_t_s0_base_single.pth ^
        --model maxvit_t --tag s0_base_single

    # 不启用 TTA（与训练期口径不同时用于对照）
    python scripts/reval_closed_set.py --ckpt ... --tta 0

输出 JSON 写到 --out（默认 output/void_class_results/probe/closed_set_<tag>.json）。
"""
import os
import sys
import json
import argparse
import datetime

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_common import (build_eval_model, load_ckpt, label_space,  # noqa: E402
                          void_index_set, resolve_processed_root,
                          build_eval_loaders)
from utils.config import get_config                                   # noqa: E402
from training.void_class import collect_samples                       # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def parse_args():
    ap = argparse.ArgumentParser(description="只读复评：开放集 / 闭集双口径")
    ap.add_argument("--ckpt", required=True, help="已训好的 6650 类 checkpoint 路径")
    ap.add_argument("--model", choices=["fusion", "maxvit_t"], default="maxvit_t")
    ap.add_argument("--tag", default="run", help="写进输出 JSON，便于与附录 B 对照")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--tta", type=int, default=1, help="是否启用测试时增广（默认 1）")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-batches", type=int, default=0,
                    help=">0 时只跑前 N 个 batch（冒烟用）")
    ap.add_argument("--dump-predictions", type=int, default=1,
                    help="是否导出逐样本预测（McNemar 配对检验需要）")
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def count_train_images(root, class_names, c2i):
    """统计每个类的训练图像数（用于表 6 的分层）。只读目录，不加载图片。"""
    train_root = os.path.join(root, "train")
    counts = {}
    if not os.path.isdir(train_root):
        return counts
    for name in class_names:
        d = os.path.join(train_root, name)
        if not os.path.isdir(d):
            continue
        n = 0
        for f in os.listdir(d):
            if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png"):
                n += 1
        counts[c2i[name]] = n
    return counts


def main():
    args = parse_args()
    config = get_config()
    root = resolve_processed_root(config, args.data_root)
    image_size = int(args.img_size or config['augmentation']['train']['image_size'])
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    c2i, info, eval_names, void_names = label_space(root, "full")
    n_total = info["n_total"]
    void_idx = void_index_set(c2i, void_names)
    allowed = torch.ones(n_total, dtype=torch.bool)
    for i in void_idx:
        allowed[i] = False
    print(f"标签空间: total={n_total} eval={info['n_eval']} void={info['n_void']}")

    model = build_eval_model(args.model, n_total, scheme=0)
    model = model.to(device)
    missing, unexpected = load_ckpt(model, args.ckpt, device, strict=False)
    if missing:
        print(f"⚠️ 缺失权重键 {len(missing)} 个（示例：{missing[:3]}）")
    if unexpected:
        print(f"⚠️ 多余权重键 {len(unexpected)} 个（示例：{unexpected[:3]}）")
    model.eval()

    # --data-root 必须显式回写 config，否则 build_loaders 会去读默认数据根
    _, test_loader = build_eval_loaders(config, c2i, image_size,
                                        args.batch_size, root=root)

    # ---------- TTA 配置（与 training/train.py 同源） ----------
    from training import tta as tta_module
    tta_cfg = tta_module.build_tta_config(dict(config.get('tta', {}) or {}))
    use_tta = bool(args.tta) and tta_cfg['enabled']
    gray_norm = bool(config.get('augmentation', {}).get('gray_norm', False))
    tta_mean = ((0.485 + 0.456 + 0.406) / 3.0,) * 3 if gray_norm else tta_module.IMAGENET_MEAN
    tta_std = ((0.229 + 0.224 + 0.225) / 3.0,) * 3 if gray_norm else tta_module.IMAGENET_STD
    amp = device.type == 'cuda'

    all_logits, all_labels = [], []
    with torch.no_grad():
        for bi, (inputs, labels) in enumerate(tqdm(test_loader, desc="reval")):
            if args.max_batches and bi >= args.max_batches:
                break
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if use_tta:
                logits = tta_module.tta_predict(
                    model, inputs, scales=tta_cfg['scales'],
                    rotations=tta_cfg['rotations'], mean=tta_mean, std=tta_std,
                    amp=amp, return_probs=tta_cfg['probs'])
            else:
                logits = model(inputs)
            all_logits.append(logits.float().cpu())
            all_labels.append(labels.cpu())
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    n = labels.numel()
    print(f"测试样本: {n}")

    # ---------- 两种口径 ----------
    neg = torch.finfo(logits.dtype).min
    closed_logits = logits.masked_fill(~allowed.view(1, -1), neg)
    pred_open = logits.argmax(1)
    pred_closed = closed_logits.argmax(1)

    correct_open = pred_open.eq(labels)
    correct_closed = pred_closed.eq(labels)
    acc_open = float(correct_open.float().mean())
    acc_closed = float(correct_closed.float().mean())

    in_void = torch.zeros(n, dtype=torch.bool)
    for i in void_idx:
        in_void |= pred_open.eq(i)
    in_void_rate = float(in_void.float().mean())
    # 落进 void 的那些样本里，有多少在闭集口径下被救回为正确
    recovered = float((in_void & correct_closed).sum()) / max(int(in_void.sum()), 1)
    delta_protocol = acc_closed - acc_open

    # ---------- 逐类准确率 ----------
    train_counts = count_train_images(root, eval_names, c2i)
    per_class = {}
    eval_idx = [c2i[x] for x in eval_names if x in c2i]
    for c in eval_idx:
        m = labels.eq(c)
        k = int(m.sum())
        if k == 0:
            continue
        per_class[int(c)] = {
            "name": next((nm for nm, i in c2i.items() if i == c), str(c)),
            "n_test": k,
            "acc_closed": float(pred_closed[m].eq(labels[m]).float().mean()),
            "acc_open": float(pred_open[m].eq(labels[m]).float().mean()),
            "n_train": int(train_counts.get(c, 0)),
        }

    # ---------- 分层（图 5 的区间） ----------
    bins = [(15, 19), (20, 24), (25, 49), (50, 10 ** 9)]
    bin_names = ["15–19", "20–24", "25–49", "≥50"]
    strata = {}
    for (lo, hi), bname in zip(bins, bin_names):
        tot, hit_o, hit_c, ncls = 0, 0, 0, 0
        for c, rec in per_class.items():
            if lo <= rec["n_train"] <= hi:
                tot += rec["n_test"]
                hit_c += rec["acc_closed"] * rec["n_test"]
                hit_o += rec["acc_open"] * rec["n_test"]
                ncls += 1
        strata[bname] = {
            "classes": ncls, "samples": tot,
            "acc_closed": (100. * hit_c / tot) if tot else None,
            "acc_open": (100. * hit_o / tot) if tot else None,
        }

    out = {
        "tag": args.tag, "model": args.model, "ckpt": args.ckpt,
        "n_test": int(n), "tta": bool(use_tta),
        "open_set_accuracy": 100. * acc_open,
        "closed_set_accuracy": 100. * acc_closed,
        "delta_protocol_pp": 100. * delta_protocol,
        "open_argmax_in_void_rate": 100. * in_void_rate,
        "recovered_rate_among_void": 100. * recovered,
        "strata_by_train_count": strata,
        "per_class": per_class,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    if args.dump_predictions:
        out["pred_open"] = pred_open.tolist()
        out["pred_closed"] = pred_closed.tolist()
        out["labels"] = labels.tolist()

    out_dir = args.out or os.path.join(
        _ROOT, "output", "void_class_results", "probe")
    os.makedirs(out_dir, exist_ok=True)
    fpath = os.path.join(out_dir, f"closed_set_{args.tag}.json")
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=" * 66)
    print(f" 开放集准确率      A_open   = {100.*acc_open:.2f}%")
    print(f" 闭集准确率        B_closed = {100.*acc_closed:.2f}%")
    print(f" 协议增益  Δ_protocol        = {100.*delta_protocol:+.2f} pp")
    print(f" 开放集 argmax 落入 void 比例 = {100.*in_void_rate:.2f}%   （Δ 的上界）")
    print(f" 其中被闭集口径救回的比例     = {100.*recovered:.2f}%")
    print("-" * 66)
    for b, rec in strata.items():
        print(f" 每类训练图 {b:>6} | 类数 {rec['classes']:>4} | "
              f"闭集 " +
              (f"{rec['acc_closed']:.2f}%" if rec['acc_closed'] is not None else "n/a"))
    print(f" ✅ 已写出 {fpath}")


if __name__ == "__main__":
    main()
