# -*- coding: utf-8 -*-
"""
三路对照实验：隔离 Sub-center（B4）的池化方式对训练动态的影响。

背景
----
MaxViT-V3 首轮真实训练出现 "Train Acc 100.00% / Val Acc 0.00%"。
V2（K=1，无子中心）在同一数据上是健康的 77% / 92%。
唯一涉及"标签 ↔ logits"的差异常量就是 num_subcenters=3 及其池化方式。

两个嫌疑（均已写在 MarginHead 的 docstring 里）：
  S1 训练期对 K 个子中心取 max —— 模型可给每张训练图分配一个专属子中心，
     退化成最近邻记忆器，训练准确率虚高、验证集崩塌。
  S2 目标类非主导子中心用乘性缩放 `cos * neg_scale` —— 余弦为负时乘 <1
     反而变大，max 会选中"没吃间隔"的那个，间隔惩罚被绕过。

三组对照（其余超参完全相同、随机种子相同）
------------------------------------------
  A. K=1              —— 基线（等价于 V2 的分类头）
  B. K=3 + max        —— 修复前的旧行为（嫌疑配置）
  C. K=3 + logsumexp  —— 修复后（Sub-center ArcFace 原文的分母形式）

数据：合成"伪古文字"，同类共享笔画原型 + 每图抖动，train/val 严格不重叠。
"""
import os
import sys
import logging
import time

sys.path.insert(0, r"F:\OBWX")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import datasets
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.WARNING)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".tmp_ablate")
NUM_CLASSES = 12
TRAIN_PER_CLASS = 8          # 96 张训练
VAL_PER_CLASS = 4            # 48 张验证
IMG = 224
EPOCHS = 10
BATCH = 16
LR = 5e-3                    # 随机初始化 + 短周期，用大 lr 放大训练动态差异


# ------------------------------------------------------------
# 合成数据：同类共享"笔画原型"，每张图独立抖动 → 可学且 train/val 不重叠
# ------------------------------------------------------------
def make_split(split, per_class):
    off = 0 if split == "train" else 500
    for c in range(NUM_CLASSES):
        d = os.path.join(ROOT, split, f"class_{c:02d}")
        os.makedirs(d, exist_ok=True)
        proto = np.random.default_rng(7777 * c + 13)
        strokes = []
        for _ in range(5):
            x0, y0 = (int(v) for v in proto.integers(30, IMG - 30, 2))
            x1 = int(np.clip(x0 + proto.integers(-70, 70), 15, IMG - 15))
            y1 = int(np.clip(y0 + proto.integers(-70, 70), 15, IMG - 15))
            strokes.append((x0, y0, x1, y1, int(proto.integers(3, 9))))
        for i in range(per_class):
            r = np.random.default_rng(90000 + 1000 * c + off + i)
            img = np.full((IMG, IMG), 255, np.uint8)
            for (x0, y0, x1, y1, th) in strokes:
                jx, jy = int(r.integers(-8, 9)), int(r.integers(-8, 9))
                cv2.line(img, (x0 + jx, y0 + jy), (x1 + jx, y1 + jy), 0, th)
            cv2.imwrite(os.path.join(d, f"{i:03d}.png"), img)


class _AlbWrapper:
    """ImageFolder 是位置调用 transform(x)，albumentations 要命名参数。"""

    def __init__(self, tf):
        self.tf = tf

    def __call__(self, img):
        return self.tf(image=np.array(img))["image"]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += model(x).argmax(1).eq(y).sum().item()
        total += y.size(0)
    return 100.0 * correct / max(total, 1)


def run_arm(name, k, pool, tl, vl, device):
    from models.maxvit_v2 import MaxViTv2Classifier

    torch.manual_seed(0)          # 三组完全相同的初始化，保证可比
    np.random.seed(0)

    cfg = dict(backbone="maxvit_t", pretrained=False, freeze_strategy="full",
               pool_type="gem_max", num_levels=3, use_channel_gate=True,
               use_strip_pool=True, use_stroke_branch=True, stroke_dim=256,
               head_type="arcface", margin_scale=30.0, margin_m=0.35,
               feat_dim=512, neck_dim=512, neck_dropout=0.3, gem_p=3.0,
               num_subcenters=k, subcenter_neg_margin=0.5,
               subcenter_pool=pool,
               drop_path=0.4, layer_decay=0.75)
    model = MaxViTv2Classifier(NUM_CLASSES, config=cfg).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=5e-2)
    crit = nn.CrossEntropyLoss()

    print(f"\n===== {name}  (K={k}, pool={pool}) =====")
    print(f"{'ep':>3} {'train':>8} {'val':>8} {'gap':>8}")
    for ep in range(EPOCHS):
        model.train()
        correct = total = 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x, y)
            loss = crit(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            correct += out.argmax(1).eq(y).sum().item()
            total += y.size(0)
        tr = 100.0 * correct / total
        va = evaluate(model, vl, device)
        print(f"{ep+1:>3} {tr:>7.2f}% {va:>7.2f}% {tr-va:>+7.2f}", flush=True)
    return tr, va


def main():
    if not os.path.exists(os.path.join(ROOT, "train")):
        make_split("train", TRAIN_PER_CLASS)
    if not os.path.exists(os.path.join(ROOT, "val")):
        make_split("val", VAL_PER_CLASS)

    from data.dataset import get_transform
    tf_train = get_transform(True, IMG, {"enabled": True}, True, "pad_crop")
    tf_val = get_transform(False, IMG, {"enabled": True}, True, "pad_crop")
    tr = datasets.ImageFolder(os.path.join(ROOT, "train"), _AlbWrapper(tf_train))
    va = datasets.ImageFolder(os.path.join(ROOT, "val"), _AlbWrapper(tf_val))
    print("类别数:", len(tr.classes), "| train:", len(tr), "| val:", len(va))
    print("class_to_idx 一致:", tr.class_to_idx == va.class_to_idx)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tl = DataLoader(tr, batch_size=BATCH, shuffle=True, num_workers=0)
    vl = DataLoader(va, batch_size=BATCH, shuffle=False, num_workers=0)

    arms = [("A. K=1 基线", 1, "logsumexp"),
            ("B. K=3 + max（旧行为）", 3, "max"),
            ("C. K=3 + logsumexp（修复后）", 3, "logsumexp")]

    summary = []
    for name, k, pool in arms:
        t0 = time.time()
        tr_acc, va_acc = run_arm(name, k, pool, tl, vl, device)
        summary.append((name, tr_acc, va_acc, tr_acc - va_acc))
        print(f"  ⏱ {time.time()-t0:.0f}s", flush=True)

    print("\n================ 汇总 ================")
    print(f"{'配置':<28}{'train':>9}{'val':>9}{'gap':>9}")
    for name, t, v, g in summary:
        print(f"{name:<28}{t:>8.2f}%{v:>8.2f}%{g:>+8.2f}")
    print("\ngap = train - val，越大说明记忆化越强、泛化越差。")


if __name__ == "__main__":
    main()
