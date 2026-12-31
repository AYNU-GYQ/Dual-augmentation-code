"""
scripts/aug_view_probe.py
=========================
量化「双增广」的两个可检验属性 —— 论文 §5.1 承诺、但此前没有任何数字的
「视图独立性」与「增广强度」。

为什么需要
----------
§3.3 反复强调「两次增强参数完全独立随机采样，以最大化视图间差异、避免正样本对
退化为近恒等复制」，但"足够独立""足够强"始终没有度量。§5.1 又承认"增强过强会
破坏判别性拓扑"，同样没有数值。审稿人会直接问：你怎么度量"独立"和"强"？

本脚本给出两个可报告的量化指标（**不需要训练**）：

  (i) 视图相似度分布
      同一原图的两个视图在**像素空间**与（若给了 --ckpt）**投影特征空间**的
      余弦相似度分布（mean / std / 分位数）。上界是恒等复制的 1.0；
      若实测均值贴近 1.0，说明增广太弱、正样本对退化。

  (ii) 增广强度扫描
      --alphas 给一组强度系数（只缩放 rotate/elastic/grid 等幅度键，不改触发
      概率），分别报告上述相似度。它与训练侧的 --aug-alpha 是同一个旋钮，
      因此相似度曲线可以与「α → 闭集准确率」的消融曲线放在同一张图里。

用法
----
    python scripts/aug_view_probe.py --alphas 0.25,0.5,1.0,1.5 --n 400
    python scripts/aug_view_probe.py --ckpt <best.pth> --model maxvit_t \
        --alphas 0.25,0.5,1.0 --n 200

输出 JSON：output/void_class_results/probe/aug_view_<tag>.json
"""
import os
import sys
import json
import random
import argparse
import datetime

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_common import (build_eval_model, load_ckpt, label_space,   # noqa: E402
                          resolve_processed_root, project_features)
from utils.config import get_config               # noqa: E402
from training.void_class import collect_samples   # noqa: E402
from data.ancient_augment import scale_ancient_cfg  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def parse_args():
    ap = argparse.ArgumentParser(description="双增广视图独立性与强度扫描")
    ap.add_argument("--alphas", default="0.25,0.5,1.0,1.5",
                    help="强度系数列表（与训练侧 --aug-alpha 同一旋钮）")
    ap.add_argument("--n", type=int, default=400, help="抽样多少张训练图")
    ap.add_argument("--ckpt", default=None,
                    help="给了就额外报告投影特征空间的视图相似度")
    ap.add_argument("--model", choices=["fusion", "maxvit_t"], default="maxvit_t")
    ap.add_argument("--scheme", type=int, default=0)
    ap.add_argument("--tag", default="probe")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def to_tensor(out):
    if isinstance(out, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(out.transpose(2, 0, 1)))
    return out


def cos_sim(a, b):
    a = a.float().reshape(a.shape[0], -1)
    b = b.float().reshape(b.shape[0], -1)
    a = a / (a.norm(dim=1, keepdim=True) + 1e-12)
    b = b / (b.norm(dim=1, keepdim=True) + 1e-12)
    return (a * b).sum(dim=1)


def main():
    args = parse_args()
    random.seed(42)
    np.random.seed(42)
    config = get_config()
    root = resolve_processed_root(config, args.data_root)
    image_size = int(args.img_size or config['augmentation']['train']['image_size'])
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    c2i, info, _, _ = label_space(root, "full")
    all_train = collect_samples(root, "train", c2i)
    random.shuffle(all_train)
    items = all_train[:args.n]
    print(f"抽样 {len(items)} 张训练图")

    from data.dataset import get_transform
    aug_cfg = config.get('augmentation', {})
    common = dict(gray_norm=aug_cfg.get('gray_norm', False),
                  resize_mode=aug_cfg.get('resize_mode', 'resize'))

    model = None
    if args.ckpt:
        model = build_eval_model(args.model, info["n_total"], scheme=args.scheme)
        model = model.to(device)
        m_, u_ = load_ckpt(model, args.ckpt, device, strict=False)
        print(f"权重装载：missing={len(m_)} unexpected={len(u_)}")
        model.eval()

    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    results = {}
    for alpha in alphas:
        scaled, applied = scale_ancient_cfg(aug_cfg.get('ancient', None), alpha)
        tf = get_transform(train=True, image_size=image_size,
                           ancient_cfg=scaled, **common)
        pix_sims, feat_sims, l1s = [], [], []
        for path, _ in tqdm(items, desc=f"alpha={alpha}"):
            img = np.array(Image.open(path).convert("RGB"))
            v1 = to_tensor(tf(image=img)["image"])
            v2 = to_tensor(tf(image=img)["image"])
            pix_sims.append(float(cos_sim(v1.unsqueeze(0), v2.unsqueeze(0))[0]))
            l1s.append(float((v1 - v2).abs().mean()))
            if model is not None:
                with torch.no_grad():
                    x = torch.stack([v1, v2], dim=0).to(device)
                    f = project_features(model, x)
                    feat_sims.append(float((f[0:1] @ f[1:2].t())[0, 0]))
        rec = {
            "alpha": alpha,
            "scaled_keys": len(applied),
            "pixel_cosine_mean": float(np.mean(pix_sims)),
            "pixel_cosine_std": float(np.std(pix_sims)),
            "pixel_cosine_p05": float(np.percentile(pix_sims, 5)),
            "pixel_cosine_p95": float(np.percentile(pix_sims, 95)),
            "mean_abs_diff": float(np.mean(l1s)),
        }
        if feat_sims:
            rec["feature_cosine_mean"] = float(np.mean(feat_sims))
            rec["feature_cosine_std"] = float(np.std(feat_sims))
        results[f"alpha_{alpha}"] = rec
        print(f"  α={alpha:<5} pixel cos = {rec['pixel_cosine_mean']:.4f} "
              f"± {rec['pixel_cosine_std']:.4f}" +
              (f" | feat cos = {rec['feature_cosine_mean']:.4f}"
               if feat_sims else ""))

    out = {
        "tag": args.tag, "n_images": len(items), "img_size": image_size,
        "ckpt": args.ckpt, "alphas": alphas, "results": results,
        "identity_upper_bound": 1.0,
        "note": ("像素/特征余弦相似度越接近 1.0 说明两视图越接近恒等复制、"
                 "正样本对越弱；§5.1 的强度消融应与 --aug-alpha 的训练曲线联合读。"
                 "⚠️ 像素空间余弦在白底黑字图上会被大面积白背景系统性抬高"
                 "（实测常在 0.95 以上），因此**以特征空间余弦为主要指标**，"
                 "像素值只作辅助；未给 --ckpt 时只有像素值，须在论文中注明。"),
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    out_dir = args.out or os.path.join(
        _ROOT, "output", "void_class_results", "probe")
    os.makedirs(out_dir, exist_ok=True)
    fpath = os.path.join(out_dir, f"aug_view_{args.tag}.json")
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("=" * 66)
    print(f" 恒等复制上界 = 1.0000（越接近它，正样本对越弱）")
    print(f" ✅ 已写出 {fpath}")


if __name__ == "__main__":
    main()
