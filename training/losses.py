"""
损失函数

现状
----
training/train.py:210 目前是写死的 `nn.CrossEntropyLoss(label_smoothing=0.1)`，
无法处理类别不均衡，也无法按 config 调整。

本模块提供三种可直接替换的损失函数，并给出 LDAM 风格的类间间隔计算工具：

    ce      —— 标签平滑交叉熵（与现状一致，作为对照基线）
    weighted—— 每类权重交叉熵（2026-10-08 为「仅训练类」方案 2 新增：
               降低 val/test 中不出现类别的损失贡献）
    cb      —— Class-Balanced CE（Cui et al., CVPR 2019）：
               用"有效样本数"给尾部类别加权，是长尾分类最稳的基线之一
    focal   —— Focal Loss：降低易分样本权重，让优化聚焦在困难样本上
    ldam_*  —— 标签分布感知间隔（LDAM, NeurIPS 2019）：
               给样本少的类更大的间隔；2026 年《电子与信息学报》的甲骨文长尾识别工作
               正是用"混合增强 + 标签分布感知间隔损失 + 难度自适应采样"两阶段方案，
               在 OBC306 上做到 94.34% 总准确率。

使用
----
    from training.losses import build_criterion, ldam_margins
    criterion = build_criterion(config.get('loss', {}), class_counts=counts)
"""

import logging
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def compute_class_counts(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    """统计每个类别的样本数（用于类别均衡加权 / LDAM 间隔）。"""
    counts = torch.zeros(num_classes, dtype=torch.long)
    for y in labels:
        counts[int(y)] += 1
    return counts


def ldam_margins(class_counts, num_classes: int, max_m: float = 0.5,
                 power: float = 0.25) -> torch.Tensor:
    """
    LDAM 的类间间隔：Δ_j ∝ C / n_j^{1/4}，再归一化到最大值为 max_m。

    Args:
        class_counts: 每类样本数，长度 = num_classes
        num_classes:  类别总数
        max_m:        最大间隔（余弦空间，0.3~0.6 之间调）
        power:        指数，原论文用 0.25

    Returns:
        (num_classes,) 的间隔向量，样本越少的类间隔越大
    """
    counts = torch.as_tensor(class_counts, dtype=torch.float32).clone()
    counts = torch.clamp(counts, min=1.0)
    delta = num_classes / counts.pow(power)        # ∝ C / n_j^(1/4)
    delta = delta / delta.max()
    return delta * float(max_m)


class ClassBalancedCE(nn.Module):
    """
    Class-Balanced Cross Entropy（Cui et al., CVPR 2019）。

    weight_j = (1 - beta) / (1 - beta^{n_j})，再归一化使平均权重为 1。
    beta ∈ [0, 1)：0 退化为普通 CE；0.9999 适合极端长尾。
    """

    def __init__(self, class_counts, num_classes: int, beta: float = 0.999,
                 label_smoothing: float = 0.1):
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float32).clamp(min=1.0)
        effective = (1.0 - beta ** counts)
        weights = (1.0 - beta) / effective
        weights = weights / weights.mean()
        self.register_buffer("weights", weights)
        self.label_smoothing = float(label_smoothing)
        logger.info(
            f"⚖️ ClassBalancedCE: beta={beta}, weight range="
            f"[{weights.min():.3f}, {weights.max():.3f}]"
        )

    def forward(self, logits, target):
        return F.cross_entropy(logits, target, weight=self.weights,
                               label_smoothing=self.label_smoothing)


class ClassWeightedCE(nn.Module):
    """
    带每类权重的交叉熵。

    用于「仅训练类（void class）」的方案 2：降低那些在 val/test 里根本不出现的
    类别的损失贡献（默认 0.2~0.5），让表征容量优先服务可评测类。

    权重向量由 training.void_class.build_class_weights 生成，长度必须等于类别数。
    """

    def __init__(self, weight: torch.Tensor, label_smoothing: float = 0.1):
        super().__init__()
        w = torch.as_tensor(weight, dtype=torch.float32).clone().view(-1)
        if bool((w < 0).any()):
            raise ValueError("类权向量出现负值")
        if not bool((w > 0).any()):
            raise ValueError("类权向量全为 0，损失会恒等于 0")
        self.register_buffer("weight", w)
        self.label_smoothing = float(label_smoothing)
        logger.info(
            f"⚖️ ClassWeightedCE: weight range=[{w.min():.3f}, {w.max():.3f}], "
            f"n_evaluatable={int((w == w.max()).sum())}"
        )

    def forward(self, logits, target):
        return F.cross_entropy(logits, target,
                               weight=self.weight.to(device=logits.device),
                               label_smoothing=self.label_smoothing)


class FocalLoss(nn.Module):
    """
    Focal Loss（Lin et al., ICCV 2017）。

    gamma=0 退化为普通 CE；细粒度 / 难样本场景下常用 1.0~2.0。
    """

    def __init__(self, gamma: float = 1.5, label_smoothing: float = 0.0,
                 weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.weight = weight

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, reduction="none",
                             weight=self.weight, label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def build_criterion(cfg: dict = None, class_counts=None, num_classes: int = None) -> nn.Module:
    """
    构造损失函数。

    cfg 支持：
        type            : "ce" | "cb" | "focal" | "weighted"，默认 "ce"
        label_smoothing : float，默认 0.1
        beta            : ClassBalancedCE 的 beta，默认 0.999
        gamma           : FocalLoss 的 gamma，默认 1.5
        class_weights   : weighted 必需，长度 = 类别数的权重序列
    """
    cfg = cfg or {}
    loss_type = str(cfg.get("type", "ce")).lower()
    label_smoothing = float(cfg.get("label_smoothing", 0.1))

    if loss_type == "ce":
        if label_smoothing > 0:
            logger.info(f"🎯 Loss: CrossEntropyLoss(label_smoothing={label_smoothing})")
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    if loss_type in ("cb", "class_balanced", "balanced"):
        if class_counts is None or num_classes is None:
            logger.warning("⚠️ 缺少 class_counts / num_classes，ClassBalancedCE 退化为普通 CE。")
            return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        return ClassBalancedCE(
            class_counts, num_classes,
            beta=float(cfg.get("beta", 0.999)),
            label_smoothing=label_smoothing,
        )

    if loss_type in ("weighted", "weighted_ce", "class_weight"):
        weights = cfg.get("class_weights")
        if weights is None:
            raise ValueError("loss.type='weighted' 需要提供 cfg['class_weights']")
        w = torch.as_tensor(weights, dtype=torch.float32)
        if num_classes is not None and w.numel() != int(num_classes):
            raise ValueError(
                f"class_weights 长度 {w.numel()} 与类别数 {num_classes} 不一致")
        return ClassWeightedCE(w, label_smoothing=label_smoothing)

    if loss_type == "focal":
        weight = None
        if cfg.get("use_class_weight", False) and class_counts is not None and num_classes is not None:
            counts = torch.as_tensor(class_counts, dtype=torch.float32).clamp(min=1.0)
            weight = counts.sum() / counts
            weight = weight / weight.mean()
        logger.info(f"🎯 Loss: FocalLoss(gamma={cfg.get('gamma', 1.5)})")
        return FocalLoss(gamma=float(cfg.get("gamma", 1.5)),
                         label_smoothing=label_smoothing, weight=weight)

    raise ValueError(
        f"未知损失函数类型: {loss_type!r}（可选 ce / cb / focal / weighted）。"
        f"若在远端机器上报此错，多半是远端 losses.py 版本过旧，请与本机同步。")
