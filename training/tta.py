"""
测试时增强（Test-Time Augmentation, TTA）

为什么要用
----------
TTA 是唯一"不用重新训练就能涨点"的手段，代价只是推理时间。在细粒度分类上通常 +0.3~0.8%，
对本项目（古文字类别多、类间差异小）性价比很高。

古文字上的硬性约束
------------------
**禁用水平 / 垂直翻转**。古文字有明确方向与镜像异义（"左""右"、"人""入"等在部分书体中
仅靠笔画朝向区分），dataset.py 的训练增强已经遵循这一点，TTA 必须同样遵守。

因此本模块默认只做两类扰动：
    1. 多尺度：把输入缩放到若干比例后再取中心区域（模拟不同刻写尺寸）
    2. 小角度旋转：±3~4°，白底填充（模拟拓印摆放误差）

白底填充值必须换算到**归一化后的数值空间**：白 = (1 - mean) / std。
若开启 gray_norm（三通道同值），传 mean=[0.449]*3, std=[0.226]*3 即可。
"""

import logging
from typing import Sequence

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _white_fill(mean, std, device, dtype):
    """把"白色像素 (1.0)"换算到归一化后的数值空间。"""
    m = torch.tensor(mean, device=device, dtype=dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device, dtype=dtype).view(1, 3, 1, 1)
    return (1.0 - m) / s


def _scale_view(x: torch.Tensor, scale: float) -> torch.Tensor:
    """
    按 scale 缩放后取中心区域，保持输出尺寸与输入一致。

    scale > 1：先放大再中心裁切（等价于"看得更近"）
    scale < 1：先缩小再白底填充（等价于"看得更远"）
    """
    if abs(scale - 1.0) < 1e-6:
        return x
    b, _, h, w = x.shape
    if scale > 1.0:
        nh, nw = int(round(h * scale)), int(round(w * scale))
        big = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        top, left = (nh - h) // 2, (nw - w) // 2
        return big[:, :, top:top + h, left:left + w]
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    small = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
    return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)


def _rotate_view(x: torch.Tensor, angle: float, fill) -> torch.Tensor:
    """
    绕中心旋转 angle 度，空白（画布外）区域填白（归一化空间下的白）。

    用一张全 1 图与同一采样网格得到"有效区域掩码"，再按掩码混合，
    避免直接依赖"像素恰好等于 0"来判断空白处。
    """
    if abs(angle) < 1e-6:
        return x
    b = x.shape[0]
    rad = angle * 3.141592653589793 / 180.0
    cos_t = torch.cos(torch.tensor(rad, device=x.device, dtype=x.dtype))
    sin_t = torch.sin(torch.tensor(rad, device=x.device, dtype=x.dtype))

    theta = torch.zeros(1, 2, 3, device=x.device, dtype=x.dtype)
    theta[0, 0, 0] = cos_t
    theta[0, 0, 1] = -sin_t
    theta[0, 1, 0] = sin_t
    theta[0, 1, 1] = cos_t
    grid = F.affine_grid(theta.expand(b, -1, -1), list(x.shape), align_corners=False)

    rotated = F.grid_sample(x, grid, mode="bilinear",
                            padding_mode="zeros", align_corners=False)
    mask = F.grid_sample(torch.ones(b, 1, *x.shape[-2:], device=x.device, dtype=x.dtype),
                         grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return rotated * mask + fill.expand_as(rotated) * (1.0 - mask)


@torch.no_grad()
def tta_predict(model, x: torch.Tensor,
                scales: Sequence[float] = (1.0,),
                rotations: Sequence[float] = (0.0,),
                mean=IMAGENET_MEAN, std=IMAGENET_STD,
                amp: bool = False, amp_dtype=torch.float16,
                return_probs: bool = False):
    """
    对 batch x 做 TTA 并平均 logits / 概率。

    Args:
        model:        任意返回 (B, C) logits 的模型
        x:            已归一化的输入 (B, 3, H, W)
        scales:       多尺度列表，如 (0.9, 1.0, 1.1)
        rotations:    小角度列表（度），如 (-4, 0, 4)
        mean / std:   归一化参数，用于计算"白"的填充值
        amp:          是否用自动混合精度前向
        return_probs: True 返回 softmax 概率平均，False 返回 logits 平均

    Returns:
        (B, C) 张量
    """
    fill = _white_fill(mean, std, x.device, x.dtype)
    was_training = model.training
    model.eval()

    accumulator = None
    n_views = 0
    try:
        for s in scales:
            base = _scale_view(x, float(s))
            for r in rotations:
                view = _rotate_view(base, float(r), fill)
                if amp:
                    with torch.autocast(device_type=x.device.type, dtype=amp_dtype):
                        out = model(view)
                else:
                    out = model(view)
                out = out.float()
                if return_probs:
                    out = torch.softmax(out, dim=1)
                accumulator = out if accumulator is None else accumulator + out
                n_views += 1
    finally:
        model.train(was_training)

    return accumulator / max(n_views, 1)


def build_tta_config(cfg: dict = None):
    """
    从 config['tta'] 解析 TTA 参数。

    cfg:
        enabled   : bool，默认 False
        scales    : list[float]，默认 [1.0]
        rotations : list[float]，默认 [0.0]
        probs     : bool，是否用概率平均，默认 False
    """
    cfg = cfg or {}
    return {
        "enabled": bool(cfg.get("enabled", False)),
        "scales": tuple(cfg.get("scales", [1.0])),
        "rotations": tuple(cfg.get("rotations", [0.0])),
        "probs": bool(cfg.get("probs", False)),
    }
