# -*- coding: utf-8 -*-
"""
data/published_augment.py
=========================
论文表 7「与已发表方法对比」所用三条增广管线的**独立实现**。

隔离声明（务必遵守）
--------------------
* 本文件为**新增文件**，不 import 之后修改 `data/ancient_augment.py` 的任何对象，
  也不对 `training/run_v2.py` 做任何改动；
* 仅由 `training/run_table7.py` 在**进程内**替换 `run_v2.get_transform` 注入，
  不写回任何 config 文件、不改变既有脚本的默认行为；
* `training/run_v2.py` 的默认增广仍是 `ancient`，本文件的存在不影响表 2–表 6
  任何既有结果的可复现性。

三个 builder 的签名与 `data/ancient_augment.build_ancient_transform` 一致，
以便直接替换：

    build_orcbert_transform(image_size, cfg=None, gray_norm=False, resize_mode="resize")
    build_ffd_transform    (image_size, cfg=None, gray_norm=False, resize_mode="resize")
    build_easy_transform   (image_size, cfg=None, gray_norm=False, resize_mode="resize")

复现忠实度（如实标注，不得在论文中拔高）
----------------------------------------
1. **FFD Augmentor**（ACCV 2022）——**机制级忠实**。
   原文为 B 样条自由形变：在控制点网格上施加随机偏移，按 B 样条基函数插值出
   稠密位移场，再重采样构造形变图。本文件 `BSplineFFD` 用
   `scipy.interpolate.RectBivariateSpline(kx=ky=3)`（三次 B 样条）插值控制点
   偏移，`cv2.remap` 重采样，四边控制点固定为零位移，与原文描述一致。
   原文另声明「每类生成 20–40 张增广图后按标准管线训练」。本复现以**在线随机增广**
   替代该离线扩样步骤（每轮每条样本独立采一次形变），二者在「期望增广多样性」上
   等价，但显式的离线扩样本文件并未实现；该差异须在表 7 表注中注明。

2. **Orc-Bert 增广器**（ACCV 2020）——**部分复现**。
   原文的增广器是**自监督学习出来的策略**（先在大规模未标注字形上预训练，
   再用学到的策略为少样本类生成视图）。本文件只复现「算子族 + 随机策略采样」
   这一层（`OrcBertPolicy`），**不含**策略学习阶段；
   完整的自监督预训练阶段由 `run_table7.py --orcbert-pretrain 1` 触发，
   当前**显式抛出 NotImplementedError**（不做静默降级），
   以免产出一个看起来跑通、实则与原文无关的数字。

3. **EASY 集合数据增强**（智能系统学报 2024）——**部分复现**。
   EASY 原生的「多骨干网络集成」按论文 §2 风险 A 的处置**不做**
   （骨干固定为本文的 MaxViT-T 单骨干）；本文件只复现其**集合数据增强**
   这一项：`EnsembleAugment` 维护 K 条互相独立的增广子流水线，
   每次调用随机抽取一条作用于该样本，即 shot 级集成。
   其「联合对比损失」由 `run_table7.py --joint-contrast 1` 承担（模型侧）。

所有 transform 的填充色一律为白（255），与 `ancient_augment` 一致——
古文字图像的背景是白的，用黑填充等于凭空造笔画。
"""
from __future__ import annotations

import random

import cv2
import numpy as np

import albumentations as A
from albumentations.pytorch import ToTensorV2

# 归一化统计量必须与 data/ancient_augment.py 完全一致，否则评测不可比
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
_GRAY_MEAN = (0.485 + 0.456 + 0.406) / 3.0
_GRAY_STD = (0.229 + 0.224 + 0.225) / 3.0
_WHITE_FILL = 255

PRESETS = ("ancient", "orcbert", "ffd", "easy")


def _mean_std(gray_norm: bool):
    if gray_norm:
        return [_GRAY_MEAN] * 3, [_GRAY_STD] * 3
    return list(IMAGENET_MEAN), list(IMAGENET_STD)


def _resize_ops(image_size: int, resize_mode: str):
    if resize_mode == "pad_crop":
        canvas = int(round(image_size * 1.15))
        return [
            A.LongestMaxSize(max_size=canvas),
            A.PadIfNeeded(min_height=canvas, min_width=canvas,
                          border_mode=cv2.BORDER_CONSTANT, fill=_WHITE_FILL, p=1.0),
            A.CenterCrop(height=image_size, width=image_size, p=1.0),
        ]
    return [A.Resize(image_size, image_size)]


def _tail(gray_norm: bool):
    mean, std = _mean_std(gray_norm)
    return [A.Normalize(mean=mean, std=std), ToTensorV2()]


# ============================================================
# 1. FFD：B 样条自由形变（ACCV 2022, FFD Augmentor）
# ============================================================
class BSplineFFD(A.ImageOnlyTransform):
    """
    控制点网格 + 三次 B 样条插值的自由形变。

    Args:
        grid:        (gh, gw) 控制点网格行列数（原文量级 4–6）
        sigma:       控制点位移标准差，按图像边长比例计
        border_fill: 边界填充值（白，避免造笔画）
    """

    def __init__(self, grid=(5, 5), sigma: float = 0.05,
                 border_fill: int = _WHITE_FILL, p: float = 0.5):
        super().__init__(p=p)
        self.grid = (int(grid[0]), int(grid[1]))
        self.sigma = float(sigma)
        self.border_fill = int(border_fill)
        if min(self.grid) < 4:
            # RectBivariateSpline 的三次样条至少需要 4 个节点
            raise ValueError(f"BSplineFFD 的控制点网格每边至少 4，收到 {self.grid}")

    def apply(self, img, **params):
        h, w = img.shape[:2]
        gh, gw = self.grid

        dy = np.random.randn(gh, gw) * self.sigma * h
        dx = np.random.randn(gh, gw) * self.sigma * w
        # 四边控制点固定：形变只发生在字形内部，不整体平移出画面
        dy[0, :] = dy[-1, :] = dy[:, 0] = dy[:, -1] = 0.0
        dx[0, :] = dx[-1, :] = dx[:, 0] = dx[:, -1] = 0.0

        from scipy.interpolate import RectBivariateSpline
        ys = np.linspace(0.0, gh - 1, gh)
        xs = np.linspace(0.0, gw - 1, gw)
        yy = np.linspace(0.0, gh - 1, h)
        xx = np.linspace(0.0, gw - 1, w)
        kx = ky = 3                      # 三次 B 样条 —— 与原文的 B-spline FFD 对齐
        sy = RectBivariateSpline(ys, xs, dy, kx=kx, ky=ky, s=0)
        sx = RectBivariateSpline(ys, xs, dx, kx=kx, ky=ky, s=0)

        map_y = np.arange(h, dtype=np.float32)[:, None] + sy(yy, xx).astype(np.float32)
        map_x = np.arange(w, dtype=np.float32)[None, :] + sx(yy, xx).astype(np.float32)

        return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(self.border_fill,) * img.shape[2])

    def get_transform_init_args_names(self):
        return ("grid", "sigma", "border_fill")


def build_ffd_transform(image_size: int = 224, cfg: dict = None,
                        gray_norm: bool = False, resize_mode: str = "resize"):
    """
    FFD Augmentor（ACCV 2022）：B 样条自由形变 + 轻微墨色扰动。

    cfg 键（缺省值取自原文的常用设置）：
        grid            : (5, 5)   控制点网格
        sigma           : 0.05    位移标准差（按边长比例）
        ffd_prob        : 0.8     触发概率
        brightness_prob : 0.2     墨色扰动概率
    """
    cfg = cfg or {}
    d = {"grid": (5, 5), "sigma": 0.05, "ffd_prob": 0.8, "brightness_prob": 0.2}
    d.update({k: v for k, v in cfg.items() if k in d})

    ops = list(_resize_ops(image_size, resize_mode))
    ops.append(BSplineFFD(grid=d["grid"], sigma=d["sigma"], p=d["ffd_prob"]))
    ops.append(A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1,
                                          p=d["brightness_prob"]))
    ops.extend(_tail(gray_norm))
    return A.Compose(ops)


# ============================================================
# 2. Orc-Bert 增广器（ACCV 2020）：算子族 + 随机策略采样
# ============================================================
def _orcbert_op_pool(image_size: int):
    """
    原文增广器所覆盖的扰动类型：仿射、弹性/网格形变、笔画粗细、噪声残损、
    模糊锐化、墨色。算子范围固定，采样是随机的 —— 本文件不实现策略学习。
    """
    return [
        A.Rotate(limit=15, p=1.0, fill=_WHITE_FILL, border_mode=cv2.BORDER_CONSTANT),
        A.Affine(shear=(-10, 10), p=1.0, fill=_WHITE_FILL,
                 border_mode=cv2.BORDER_CONSTANT),
        A.Affine(scale=(0.85, 1.15), p=1.0, fill=_WHITE_FILL,
                 border_mode=cv2.BORDER_CONSTANT),
        A.Affine(translate_percent=(-0.08, 0.08), p=1.0, fill=_WHITE_FILL,
                 border_mode=cv2.BORDER_CONSTANT),
        A.ElasticTransform(alpha=40, sigma=6, p=1.0,
                           fill=_WHITE_FILL, border_mode=cv2.BORDER_CONSTANT),
        A.GridDistortion(num_steps=5, distort_limit=0.15, p=1.0,
                         fill=_WHITE_FILL, border_mode=cv2.BORDER_CONSTANT),
        A.OpticalDistortion(distort_limit=0.08, p=1.0,
                            fill=_WHITE_FILL, border_mode=cv2.BORDER_CONSTANT),
        A.GaussNoise(std_range=(0.01, 0.05), p=1.0),
        A.CoarseDropout(num_holes_range=(1, 3), hole_height_range=(8, 24),
                        hole_width_range=(8, 24), fill=_WHITE_FILL, p=1.0),
        A.Blur(blur_limit=3, p=1.0),
        A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=1.0),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=1.0),
    ]


class OrcBertPolicy(A.ImageOnlyTransform):
    """
    RandAugment 式随机策略：每次调用从算子池中无放回抽 k 个依次施加。

    这是**算子族 + 随机采样**层的复现，不是原论文那个被学习出来的策略。
    """

    def __init__(self, ops, k: int = 3, p: float = 1.0):
        super().__init__(p=p)
        self.ops = list(ops)
        self.k = int(k)

    def apply(self, img, **params):
        k = min(self.k, len(self.ops))
        for op in random.sample(self.ops, k):
            img = op(image=img)["image"]
        return img

    def get_transform_init_args_names(self):
        return ("k",)


def build_orcbert_transform(image_size: int = 224, cfg: dict = None,
                            gray_norm: bool = False, resize_mode: str = "resize"):
    """
    Orc-Bert 增广器（ACCV 2020）——**部分复现**。

    ⚠️ 原论文的增广器由自监督预训练学得；本函数只提供「算子族 + 随机策略采样」。
    完整的自监督阶段请以 `run_table7.py --orcbert-pretrain 1` 触发
    （当前显式 NotImplementedError，不做静默降级）。

    cfg 键：k（每次采样的算子数，默认 3）、policy_prob（默认 1.0）
    """
    cfg = cfg or {}
    d = {"k": 3, "policy_prob": 1.0}
    d.update({k: v for k, v in cfg.items() if k in d})

    ops = list(_resize_ops(image_size, resize_mode))
    ops.append(OrcBertPolicy(_orcbert_op_pool(image_size),
                             k=d["k"], p=d["policy_prob"]))
    ops.extend(_tail(gray_norm))
    return A.Compose(ops)


# ============================================================
# 3. EASY 集合数据增强（智能系统学报 2024）
# ============================================================
def _easy_stream(image_size: int, seed_offset: int):
    """集合中的一条增广子流水线；各条的算子组合与幅度不同，构成「集合」。"""
    variant = seed_offset % 3
    body = [
        A.Rotate(limit=8 + 4 * variant, p=0.7, fill=_WHITE_FILL,
                 border_mode=cv2.BORDER_CONSTANT),
        A.Affine(shear=(-6 - 2 * variant, 6 + 2 * variant), scale=(0.9, 1.1),
                 translate_percent=(-0.05, 0.05), p=0.6, fill=_WHITE_FILL,
                 border_mode=cv2.BORDER_CONSTANT),
    ]
    if variant == 0:
        body.append(A.ElasticTransform(alpha=35, sigma=6, p=0.4,
                                       fill=_WHITE_FILL,
                                       border_mode=cv2.BORDER_CONSTANT))
    elif variant == 1:
        body.append(A.GridDistortion(num_steps=5, distort_limit=0.12, p=0.4,
                                     fill=_WHITE_FILL,
                                     border_mode=cv2.BORDER_CONSTANT))
    else:
        body.append(A.OpticalDistortion(distort_limit=0.06, p=0.4,
                                        fill=_WHITE_FILL,
                                        border_mode=cv2.BORDER_CONSTANT))
    body += [
        A.CoarseDropout(num_holes_range=(1, 3), hole_height_range=(8, 20),
                        hole_width_range=(8, 20), fill=_WHITE_FILL, p=0.25),
        A.GaussNoise(std_range=(0.01, 0.04), p=0.2),
        A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.3),
    ]
    return A.Compose(body)


class EnsembleAugment(A.ImageOnlyTransform):
    """
    集合数据增强：K 条子流水线，每次调用随机抽一条（shot 级集成）。

    与 FFD / Orc-Bert 的区别：那两者是「一条固定分布的流水线」，
    这里是「K 条流水线的离散混合」，即 EASY 的 ensemble augmented-shot。
    """

    def __init__(self, streams, p: float = 1.0):
        super().__init__(p=p)
        self.streams = list(streams)

    def apply(self, img, **params):
        return random.choice(self.streams)(image=img)["image"]

    def get_transform_init_args_names(self):
        return ()


def build_easy_transform(image_size: int = 224, cfg: dict = None,
                         gray_norm: bool = False, resize_mode: str = "resize"):
    """
    EASY 集合数据增强（智能系统学报 2024）——**部分复现**。

    按论文的风险处置，只保留「集合数据增强」一项：
      * 不做多骨干网络集成（骨干固定为本文的 MaxViT-T 单骨干）；
      * 「联合对比损失」属模型/损失侧，由 `run_table7.py --joint-contrast 1` 承担。

    cfg 键：n_streams（集合中的流水线条数，默认 4）、ensemble_prob（默认 1.0）
    """
    cfg = cfg or {}
    d = {"n_streams": 4, "ensemble_prob": 1.0}
    d.update({k: v for k, v in cfg.items() if k in d})

    n = max(1, int(d["n_streams"]))
    streams = [_easy_stream(image_size, i) for i in range(n)]
    ops = list(_resize_ops(image_size, resize_mode))
    ops.append(EnsembleAugment(streams, p=d["ensemble_prob"]))
    ops.extend(_tail(gray_norm))
    return A.Compose(ops)


# ============================================================
# 统一入口
# ============================================================
_BUILDERS = {
    "orcbert": build_orcbert_transform,
    "ffd": build_ffd_transform,
    "easy": build_easy_transform,
}


def build_preset_transform(preset: str, image_size: int = 224, cfg: dict = None,
                           gray_norm: bool = False, resize_mode: str = "resize"):
    """
    按 preset 名构造训练增广。preset="ancient" 时返回 None ——
    由调用方回退到既有的 `data/ancient_augment.build_ancient_transform`，
    保证「默认行为完全等价于既有实现」这条隔离铁律。
    """
    if preset == "ancient":
        return None
    if preset not in _BUILDERS:
        raise KeyError(f"未知增广 preset {preset!r}，可选 {sorted(_BUILDERS)}")
    return _BUILDERS[preset](image_size, cfg, gray_norm, resize_mode)


__all__ = ["PRESETS", "BSplineFFD", "OrcBertPolicy", "EnsembleAugment",
           "build_ffd_transform", "build_orcbert_transform",
           "build_easy_transform", "build_preset_transform"]
