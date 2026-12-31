"""
Mixup / CutMix

为什么要用
----------
本项目每类仅 15~20 张训练图（config.split.min_images_per_class=15），且古文字类别之间往往
只差一两笔，是典型的"少样本 + 极细粒度"场景。Mixup / CutMix 通过在样本与标签之间做线性
插值 / 区域拼接，等价于在输入空间上做平滑正则，能显著抑制过拟合。

在细粒度任务上的经验收益一般在 +1~2%（2026 年《电子与信息学报》面向长尾甲骨文识别的工作，
第一阶段即以"混合数据增强 + 标签分布感知间隔损失"为核心）。

注意
----
* CutMix 对古文字要**谨慎**：整块区域替换可能切掉关键笔画、生成"半个字"的歧义样本。
  所以这里默认 mixup 为主、cutmix 为辅（switch_prob 默认 0.25）。
* 与 ArcFace / CosFace 之类的间隔损失同时使用时，margin 只作用在 y_a 上，
  这是常见做法，但建议两者二选一先做消融。
"""

import logging

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _rand_bbox(size, lam, device):
    """CutMix 的随机矩形框（cut_rat 由 lam 反推，保证被替换面积 ≈ 1-lam）。"""
    _, _, h, w = size
    cut_rat = (1.0 - lam) ** 0.5
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)
    cx = torch.randint(0, w, (1,), device=device).item()
    cy = torch.randint(0, h, (1,), device=device).item()

    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(w, cx + cut_w // 2)
    y2 = min(h, cy + cut_h // 2)
    return x1, y1, x2, y2


class MixupCutMix:
    """
    按概率在 Mixup 与 CutMix 之间切换。

    Args:
        mixup_alpha:  Beta 分布参数，0 表示关闭 mixup
        cutmix_alpha: Beta 分布参数，0 表示关闭 cutmix
        prob:         每个 batch 施加混合的概率
        switch_prob:  在已决定混合的前提下，使用 CutMix 的概率（其余用 Mixup）
    """

    def __init__(self, mixup_alpha: float = 0.4, cutmix_alpha: float = 0.5,
                 prob: float = 0.5, switch_prob: float = 0.25):
        self.mixup_alpha = float(mixup_alpha)
        self.cutmix_alpha = float(cutmix_alpha)
        self.prob = float(prob)
        self.switch_prob = float(switch_prob)
        self.enabled = self.prob > 0 and (self.mixup_alpha > 0 or self.cutmix_alpha > 0)
        self.last_mode = "none"
        if self.enabled:
            logger.info(
                f"🎛️ Mixup/CutMix 已启用: prob={prob}, switch(cutmix)_prob={switch_prob}, "
                f"mixup_alpha={mixup_alpha}, cutmix_alpha={cutmix_alpha}"
            )

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        """
        Returns:
            mixed_x, y_a, y_b, lam
        未启用 / 本 batch 不混合时返回 (x, y, y, 1.0)。
        """
        if not self.enabled or not self.training_active():
            self.last_mode = "none"
            return x, y, y, 1.0

        device = x.device
        roll = torch.rand((), device=device).item()

        use_cutmix = (self.cutmix_alpha > 0) and (roll < self.switch_prob)
        alpha = self.cutmix_alpha if use_cutmix else self.mixup_alpha
        if alpha <= 0:
            use_cutmix = not use_cutmix
            alpha = self.cutmix_alpha if use_cutmix else self.mixup_alpha

        lam = float(torch.distributions.Beta(alpha, alpha).sample().item())
        # 保证 lam 不极端，避免产生几乎无信息的样本
        lam = max(lam, 1.0 - lam)

        batch = x.size(0)
        index = torch.randperm(batch, device=device)
        y_a, y_b = y, y[index]

        if use_cutmix:
            mixed = x.clone()
            x1, y1, x2, y2 = _rand_bbox(x.size(), lam, device)
            mixed[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
            lam_adj = 1.0 - ((x2 - x1) * (y2 - y1)) / float(x.size(-1) * x.size(-2))
            self.last_mode = "cutmix"
            return mixed, y_a, y_b, lam_adj

        mixed = lam * x + (1.0 - lam) * x[index]
        self.last_mode = "mixup"
        return mixed, y_a, y_b, lam

    def training_active(self) -> bool:
        return bool(torch.rand(()).item() < self.prob)


def mix_criterion(criterion, logits, y_a, y_b, lam):
    """混合样本的损失：按 lam 在两个标签的交叉熵之间插值。"""
    if lam >= 1.0:
        return criterion(logits, y_a)
    return lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)


def mix_accuracy(logits, y_a, y_b, lam):
    """混合样本下训练准确率的一个可解释近似（按 lam 加权）。"""
    pred = logits.argmax(dim=1)
    acc_a = (pred == y_a).float().mean()
    if lam >= 1.0:
        return acc_a
    acc_b = (pred == y_b).float().mean()
    return lam * acc_a + (1.0 - lam) * acc_b
