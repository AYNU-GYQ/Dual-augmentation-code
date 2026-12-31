# -*- coding: utf-8 -*-
"""
复现实验：MaxViT-V3 全开配置在合成数据上是否会出现
"Train Acc 100% / Val Acc 0.00%"。

用真实的 train_model + 真实 ENHANCE_V2（EMA/Mixup/TTA/warmup 全开），
数据用带类别纹理的合成 ImageFolder（保证任务可学，随机标签学不出 100%）。
"""
import os
import shutil
import sys
import logging

sys.path.insert(0, r"F:\OBWX")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import cv2
import torch
from torchvision import datasets
from torch.utils.data import DataLoader, Subset

from data.dataset import get_transform
from models.maxvit_v2 import MaxViTv2Classifier
from training.train import train_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

ROOT = os.path.join(os.path.dirname(__file__), "..", ".tmp_repro")
NUM_CLASSES = 20
PER_CLASS = 12          # 训练每类 12 张
VAL_PER_CLASS = 6
IMG = 224
EPOCHS = 4              # 与用户截图一致（epoch 3~4 出现异常）

class _AlbWrapper:
    """ImageFolder 是位置调用 transform(x)，albumentations 要求命名参数，做个适配。"""

    def __init__(self, tf):
        self.tf = tf

    def __call__(self, img):
        return self.tf(image=np.array(img))["image"]


def make_split(split, per_class):
    rng = np.random.default_rng(7)
    for c in range(NUM_CLASSES):
        d = os.path.join(ROOT, split, f"class_{c:02d}")
        os.makedirs(d, exist_ok=True)
        for i in range(per_class):
            # 类别相关的"伪笔画"纹理：随机位置粗线条，类别决定种子与位置
            r = np.random.default_rng(1000 * c + i)
            img = np.full((IMG, IMG), 255, np.uint8)
            for _ in range(5):
                x0, y0 = r.integers(20, IMG - 20, 2)
                x1 = int(np.clip(x0 + r.integers(-60, 60), 10, IMG - 10))
                y1 = int(np.clip(y0 + r.integers(-60, 60), 10, IMG - 10))
                cv2.line(img, (int(x0), int(y0)), (x1, y1), 0,
                         int(r.integers(3, 9)))
            cv2.imwrite(os.path.join(d, f"{i:03d}.png"), img)

def main():
    # 注意：不做 rmtree（批量删除受安全策略限制），数据已生成则直接复用
    if not os.path.exists(os.path.join(ROOT, "train")):
        make_split("train", PER_CLASS)
    if not os.path.exists(os.path.join(ROOT, "val")):
        make_split("val", VAL_PER_CLASS)

    cfg_aug = {"enabled": True}   # 与 config.yaml 的 ancient 一致的最小集
    tf_train = get_transform(True, IMG, cfg_aug, True, "pad_crop")
    tf_val = get_transform(False, IMG, cfg_aug, True, "pad_crop")

    tr = datasets.ImageFolder(os.path.join(ROOT, "train"), transform=_AlbWrapper(tf_train))
    va = datasets.ImageFolder(os.path.join(ROOT, "val"), transform=_AlbWrapper(tf_val))
    print("classes:", tr.classes[:5], "... 共", len(tr.classes), "类")
    print("train/val sizes:", len(tr), len(va))
    print("class_to_idx 一致性:",
          tr.class_to_idx == va.class_to_idx)

    tl = DataLoader(tr, batch_size=16, shuffle=True, num_workers=0)
    vl = DataLoader(va, batch_size=16, shuffle=False, num_workers=0)
    # test_loader 复用 val（本实验不关心 test）
    testl = DataLoader(va, batch_size=16, shuffle=False, num_workers=0)

    counts = [PER_CLASS] * NUM_CLASSES

    torch.manual_seed(0)
    cfg = dict(backbone="maxvit_t", pretrained=False, freeze_strategy="full",
               pool_type="gem_max", num_levels=3, use_channel_gate=True,
               use_strip_pool=True, use_stroke_branch=True, stroke_dim=256,
               head_type="arcface", margin_scale=30.0, margin_m=0.35,
               feat_dim=512, neck_dim=512, neck_dropout=0.3, gem_p=3.0,
               num_subcenters=3, subcenter_neg_scale=0.5,
               logit_adjust_tau=1.0, drop_path=0.4, layer_decay=0.75,
               class_counts=counts)

    model = MaxViTv2Classifier(NUM_CLASSES, config=cfg)

    config = {
        "training": {"epochs": EPOCHS, "batch_size": 16, "num_workers": 0,
                     "pin_memory": False},
        "output": {"model_save_path": os.path.join(ROOT, "out"),
                   "results_path": os.path.join(ROOT, "results")},
        "best_val_threshold": 0.1,
        "grad_clip_norm": 1.0,
        "random_seed": 42,
    }
    os.makedirs(config["output"]["model_save_path"], exist_ok=True)

    # 与 benchmark.py 的 MaxViT-V3 相同的优化器/调度/增强
    optimizer_config = {"type": "AdamW", "lr": 1e-4, "weight_decay": 6e-2}
    scheduler_config = {"type": "cosine", "T_max": EPOCHS, "eta_min": 1e-6,
                        "per_batch": False}
    enhance = {
        "warmup_epochs": 3, "warmup_start_factor": 0.01,
        "ema": {"enabled": True, "decay": 0.9995, "warmup_steps": 200},
        "mixup": {"enabled": True, "prob": 0.5, "mixup_alpha": 0.4,
                  "cutmix_alpha": 0.5, "switch_prob": 0.2},
        "tta": {"enabled": False},
    }

    train_model(model, "MaxViT-V3-repro", tl, vl, testl, config,
                optimizer_config, scheduler_config, enhance=enhance)


if __name__ == "__main__":
    main()
