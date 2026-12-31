"""
MaxViT-V2 —— 面向古文字（甲骨文 / 金文 / 战国文字）细粒度分类的 MaxViT-T 改进版

相对于 models/modern_cnns.py::MaxViTClassifier 的改动（每一项都对应文档中的一条改进项）：

    A1  分辨率解耦：可选加载 timm 的 maxvit_tiny_tf_384（原生 384×384 预训练），
        解决 torchvision maxvit_t 被硬锁在 224×224 的问题（grid_size 在构造函数中写死，
        forward 里有 torch._assert(grid_size % partition_size == 0)）。
    A2  去掉分类头的 Tanh 瓶颈：原生 classifier 为
        AdaptiveAvgPool2d → Flatten → LayerNorm → Linear → **Tanh** → Linear，
        Tanh 把 512 维嵌入压到 (-1, 1) 并在饱和区截断梯度，细粒度迁移时是明确的瓶颈。
        V2 直接从 backbone 的 stage 输出重建池化 + neck + head，绕过 classifier 的 Tanh。
    A3  池化升级：GeM / GAP+GMP 双池化（比单一 GAP 更能保留笔画的显著响应）。
    A4  多尺度融合：融合 stage[-2]（14×14×256，中层笔画特征）与 stage[-1]（7×7×512）。
    A5  通道注意力门控（灵感来自 HCT-Net, ICPR 2026 的 CCIA）：池化前对高层特征做
        通道重标定，强化笔画敏感通道。
    A6  余弦 / 加性间隔分类头（CosFace / ArcFace）：古文字类别多、每类样本少（15~20 张），
        角度间隔损失能显著提升类间可分性。
    A7  分层学习率衰减（LLRD）：stem → stage0..N-1 → 头部 逐层递增学习率，
        替代原来只有 backbone / head 两组的学习率。
    A8  渐进式解冻：提供 unfreeze_from(stage)，配合 config 中此前一直未生效的
        unfreeze_epoch 使用。
    A9  灰度 stem 对称化（可选）
    B1  条状池化（StripPooling）
    B2  显式 Sobel 笔画分支（StrokeBranch）
    B3  多级融合 + 可学习权重（MultiLevelPool，取代原 MultiScalePool）
    B4  Sub-center 抗噪分类头
    B5  Logit Adjustment 长尾校正
    B6  随机深度可调（set_stochastic_depth）

A 组见本文件，B 组实现见 models/blocks.py，方案说明见 docs/MaxViT-T改进方案.md。

    A9 说明：本项目预处理后图片是**灰度复制成 3 通道**
        （data/preprocess.py 的 cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)），
        而归一化仍用 ImageNet 三通道均值/方差，相当于给灰度图染上一层随墨色变化的伪彩色。
        本开关把 stem 卷积按输入通道取平均后除以 3，使其在"三通道相同"的输入上
        等价于一个标准灰度卷积；需与 augmentation.gray_norm=true 配套使用。

所有其他约定与既有模型保持一致：BaseClassifier 基类、init_weights 初始化、
get_param_groups 返回 [{"params":..., "lr_scale":...}]、get_features 特征提取。
"""

import logging
import re
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models

from .base import BaseClassifier
from .blocks import (
    MultiLevelPool,
    StripPooling,
    StrokeBranch,
    logit_adjust_bias,
    set_stochastic_depth,
)
from .cnn_models import init_weights

logger = logging.getLogger(__name__)


# ============================================================
# 一、backbone 解析
# ============================================================

def _drop_native_head(backbone: nn.Module) -> bool:
    """
    摘掉骨干自带的分类头（torchvision MaxVit 的 .classifier）。

    原因：本模型自建 pool/neck/head，骨干的分类头永远不会被调用。
    保留它会导致这些参数进入 optimizer 却收不到梯度，
    在 DDP 下直接抛出 "Expected to have finished reduction ... didn't receive grad"，
    单卡下也会让参数量统计虚高。

    Returns:
        是否摘除了分类头
    """
    for attr in ("classifier", "head", "fc"):
        module = getattr(backbone, attr, None)
        if isinstance(module, nn.Module) and any(True for _ in module.parameters()):
            # 仅摘除"看起来像分类头"的模块：末层是 Linear 且输出维度是类别数
            last = None
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    last = m
            if last is not None:
                setattr(backbone, attr, nn.Identity())
                logger.info(f"🧹 已摘除骨干自带的 .{attr}（未被使用，避免无梯度参数）")
                return True
    return False


def _build_backbone(name: str, pretrained: bool) -> Tuple[nn.Module, int, str]:
    """
    构建 MaxViT 骨干。

    Returns:
        (backbone, 预训练时期望的输入边长, 来源标识)

    支持的 name：
        "maxvit_t"                      -> torchvision maxvit_t, ImageNet-1K, 224
        "timm/maxvit_tiny_tf_224.in1k"  -> timm, 224
        "timm/maxvit_tiny_tf_384.in1k"  -> timm, 384（推荐：笔画细节更充分）
        "timm/maxvit_rmlp_tiny_rw_256.sw_in1k" -> timm, 256
        任意 timm MaxViT 均可，前缀 "timm/" 即可。
    """
    name = (name or "maxvit_t").strip()

    if name.lower() in ("maxvit_t", "maxvit-t", "torchvision/maxvit_t"):
        weights = tv_models.MaxVit_T_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.maxvit_t(weights=weights)
        # 原生的 classifier（含 AdaptiveAvgPool/Tanh 瓶颈）在本模型中完全不使用。
        # 必须摘掉，否则它会被计入 optimizer 的参数组却收不到梯度，
        # 在 DDP 下直接触发 "parameters that didn't receive grad" 报错。
        _drop_native_head(backbone)
        return backbone, 224, "torchvision"

    if name.lower().startswith("timm/"):
        timm_name = name.split("/", 1)[1]
        try:
            import timm  # noqa: F401  可选依赖
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                f"backbone='{name}' 需要 timm，请先 `pip install timm>=1.0`；"
                f"或改用 backbone='maxvit_t'（torchvision，224×224）。"
            ) from exc
        backbone = timm.create_model(timm_name, pretrained=pretrained, num_classes=0)
        default_cfg = getattr(backbone, "default_cfg", {}) or {}
        input_size = default_cfg.get("input_size", (3, 224, 224))
        size = int(input_size[-1])
        return backbone, size, "timm"

    raise ValueError(
        f"未知的 MaxViT-V2 backbone: {name!r}。"
        "可选：'maxvit_t' 或 'timm/<timm 模型名>'。"
    )


def _locate_stem_and_stages(backbone: nn.Module) -> Tuple[nn.Module, List[nn.Module]]:
    """
    定位 (stem, stages)。

    torchvision MaxVit  -> model.stem / model.blocks   (Sequential[MaxVitLayer])
    timm MaxVit         -> model.stem / model.stages   (Sequential[MaxVitStage])
    """
    stem = getattr(backbone, "stem", None)
    stages = getattr(backbone, "blocks", None) or getattr(backbone, "stages", None)
    if stem is None or stages is None:
        raise AttributeError(
            "无法在该 backbone 上定位 stem/stages（既无 .blocks 也无 .stages）。"
            f"模型类型：{type(backbone).__name__}"
        )
    stage_list = list(stages.children()) if isinstance(stages, nn.Module) else list(stages)
    if not stage_list:
        raise AttributeError("backbone 的 stage 列表为空，无法做多尺度融合。")
    return stem, stage_list


def symmetrize_stem_for_gray(stem: nn.Module) -> bool:
    """
    把 stem 中的第一个 3 通道卷积改写成"灰度等价"形式。

    令 w' = mean_c(w[:, c, :, :]) / 3，则对于三通道取值相同的输入 x=(g,g,g)：
        conv'(x) = Σ_c w'_c * g = 3 * (mean_c w_c / 3) * g = mean_c(w_c) * g
    与"把原始彩色卷积作用在灰度图上"的结果完全一致，且不会因为通道复制而放大 3 倍。

    前提：输入的三通道必须真的相同，即归一化也要用三通道相同的 mean/std
    （config: augmentation.gray_norm=true）。两者必须配套开启。

    Returns:
        是否成功改写
    """
    target = None
    for module in stem.modules():
        if isinstance(module, nn.Conv2d):
            target = module
            break
    if target is None or target.in_channels != 3:
        logger.warning("⚠️ 未找到 3 通道 stem 卷积，跳过灰度对称化。")
        return False

    with torch.no_grad():
        mean_w = target.weight.data.mean(dim=1, keepdim=True) / 3.0
        target.weight.data.copy_(mean_w.expand_as(target.weight.data))
    logger.info("🎨 stem 已灰度对称化（需与 augmentation.gray_norm=true 配套）")
    return True


# ============================================================
# 二、池化与注意力组件
# ============================================================

class GeM2d(nn.Module):
    """
    Generalized Mean Pooling（2D 版）。

    p=1 退化为平均池化，p→∞ 退化为最大池化。p 取 3 时对"稀疏但显著"的笔画响应
    比平均池化更敏感，是细粒度检索/分类里的标准件。
    """

    def __init__(self, p: float = 3.0, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        self.eps = eps
        if learnable:
            self.p = nn.Parameter(torch.ones(1) * p)
        else:
            self.register_buffer("p", torch.ones(1) * p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # clamp 防止 ReLU 之后的 0 值在 p<1 时产生 inf
        return F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(self.p), (1, 1)).pow(1.0 / self.p)


class MultiScalePool(MultiLevelPool):
    """
    【已废弃，仅为向后兼容保留】原两层固定拼接池化。

    新代码请直接用 models.blocks.MultiLevelPool —— 它是本类的严格推广：
    dims=[mid, high] + pool_type="gem_max" + out_dim 相同时，输出维度与
    权重排列完全一致，且额外支持任意层数与可学习融合权重。

    保留本类只是为了让 `from models import MultiScalePool` 这类旧导入不炸。
    """

    def __init__(self, high_dim: int, mid_dim: int, out_dim: int,
                 pool_type: str = "gem_max", use_multiscale: bool = True,
                 gem_p: float = 3.0):
        dims = [mid_dim, high_dim] if (use_multiscale and mid_dim > 0) else [high_dim]
        super().__init__(dims=dims, out_dim=out_dim, pool_type=pool_type, gem_p=gem_p)
        self._two_level = (len(dims) == 2)

    def forward(self, high: torch.Tensor,
                mid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        保留旧的 `(high, mid)` 双参数调用签名，内部转发给 MultiLevelPool。

        MultiLevelPool.forward 只接受一个特征序列，而旧调用方（以及旧语义）
        是两个独立张量，因此这里必须显式重写，否则继承来的签名会让
        `pool(high, mid)` 抛 TypeError。
        """
        if self._two_level and mid is not None:
            feats = [mid, high]
        else:
            feats = [high]
        return super().forward(feats)


class ChannelGate(nn.Module):
    """
    SE 式通道门控（对应 HCT-Net 的 CCIA 思路的轻量实现）。

    在池化前对高层特征做通道重标定，让网络把容量分配给对笔画判别更敏感的通道。
    参数量约 2 * C * C / r，C=512、r=16 时约 32K，可忽略。
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.net = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        return x * self.net(w).unsqueeze(-1).unsqueeze(-1)


# ============================================================
# 三、分类头
# ============================================================

class MarginHead(nn.Module):
    """
    统一分类头，支持 linear / cosine / cosface / arcface / ldam。

    - linear : 普通线性分类（等价于原实现的最后一层）
    - cosine : 特征与类中心均 L2 归一化后乘尺度 s（NormFace）
    - cosface: 余弦间隔，cos(θ_y) - m
    - arcface: 角度间隔，cos(θ_y + m)
    - ldam   : 逐类间隔的 CosFace，Δ_y = LDAM 间隔（少样本类间隔更大），
               对应长尾甲骨文识别方案中常见的"标签分布感知间隔损失"

    两个正交开关（对所有间隔型 head 均生效）：
       * num_subcenters K > 1（B4，Sub-center）：每类 K 个子中心。
         主导子中心 = 与该样本余弦最大的那个，只有它承受间隔惩罚；
         目标类的其余子中心额外减去 neg_margin（**加性**负偏置）。
         效果是主导中心吸附"干净、典型"的样本，非主导中心吸收拓片噪声与
         标注争议样本 —— 本项目的数据噪声主要来自这两处，因此比
         "按图像质量自适应 margin" 的做法（AdaFace）更对症。

         ⚠️ 两个必须注意的坑（都踩过，见 docs/MaxViT-T改进方案.md）：
           1. 非主导子中心的惩罚必须是**加性**的。早先版本用乘性
              `cos * neg_scale`，但训练初期余弦多为负，乘 0.5 会让值变大，
              再对 K 取 max 时反而选中"没吃间隔"的那个子中心 —— 间隔被绕过。
           2. 训练期**不能**对 K 取 max。max 会让每张训练图去抢占一个专属
              子中心，模型退化成最近邻记忆器：训练准确率冲到 100%，
              验证集直接崩到 0（这正是 V3 首轮的现象）。训练期必须用
              logsumexp 软池化（即 Sub-center ArcFace 原文的分母形式
              Σ_k exp(s·cos)），推理期才用 max 取主导子中心。
       * logit_adjust_tau > 0（B5，Logit Adjustment）：给 logits 加
         τ·log(π_y)，把决策边界按类先验平移。按 Menon et al. (ICLR 2021)
         的原文，**训练与推理必须同时加**（只在一侧加会让模型把
         -τ·log(π_y) 吸收进权重，推理时反而偏向少样本类）。

    推理时（labels=None）所有 head 都退化为同一形式的 (B, C) logits，
    argmax 一致，因此训/推接口与既有 train.py 完全兼容。
    """

    _TYPES = ("linear", "cosine", "cosface", "arcface", "ldam")

    def __init__(self, in_features: int, num_classes: int,
                 head_type: str = "linear", s: float = 30.0, m: float = 0.35,
                  use_bias: bool = False, margin_vec=None,
                  num_subcenters: int = 1, neg_scale: float = 0.5,
                  logit_adjust_tau: float = 0.0, class_counts=None,
                  neg_margin: float = 0.5, subcenter_pool: str = "logsumexp",
                  logit_adjust_in_eval: bool = True):
        super().__init__()
        if head_type not in self._TYPES:
            raise ValueError(f"head_type 必须是 {self._TYPES} 之一，收到 {head_type!r}")
        k = int(num_subcenters or 1)
        if k < 1:
            raise ValueError(f"num_subcenters 必须 >= 1，收到 {k}")
        if k > 1 and head_type == "linear":
            raise ValueError("head_type='linear' 不支持子中心（线性头没有余弦几何）。")

        self.head_type = head_type
        self.s = float(s)
        self.m = float(m)
        self.in_features = in_features
        self.num_classes = num_classes
        self.num_subcenters = k
        self.neg_scale = float(neg_scale)          # 已废弃，仅为兼容旧配置保留
        self.neg_margin = float(neg_margin)        # 加性负偏置（余弦空间）
        if subcenter_pool not in ("logsumexp", "max"):
            raise ValueError(
                f"subcenter_pool 必须是 'logsumexp' 或 'max'，收到 {subcenter_pool!r}"
            )
        self.subcenter_pool = subcenter_pool
        self.logit_adjust_in_eval = bool(logit_adjust_in_eval)
        self.logit_adjust_tau = float(logit_adjust_tau or 0.0)

        if margin_vec is not None:
            mv = torch.as_tensor(margin_vec, dtype=torch.float32).view(-1)
            if mv.numel() != num_classes:
                raise ValueError(
                    f"margin_vec 长度 {mv.numel()} 与 num_classes {num_classes} 不一致。"
                )
            self.register_buffer("margin_vec", mv)
        else:
            self.register_buffer("margin_vec", torch.zeros(num_classes))

        # Logit Adjustment 的加性偏置（仅训练期使用，见 forward）
        if self.logit_adjust_tau > 0:
            if class_counts is None:
                raise ValueError(
                    "logit_adjust_tau>0 需要提供 config['class_counts']（每类训练样本数）。"
                )
            bias = logit_adjust_bias(class_counts, tau=self.logit_adjust_tau)
            self.register_buffer("la_bias", bias)
        else:
            self.register_buffer("la_bias", torch.zeros(num_classes))

        self.weight = nn.Parameter(torch.empty(num_classes * k, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.bias = nn.Parameter(torch.zeros(num_classes)) if use_bias else None

        if k > 1:
            logger.info(
                f"🧩 Sub-center 已启用: K={k}, 训练池化={self.subcenter_pool}, "
                f"neg_margin={self.neg_margin}（仅主导子中心承受 {head_type} 间隔）"
            )
            # 分类头参数量 = C*K*D。类别数很大时 K>1 会急剧放大容量：
            # OBWX 是 6650 类、中位每类 15 张的少样本任务，K=3 时分类头
            # 就有 10.2M 参数，再配上 max 池化基本等于一台记忆机器。
            if num_classes >= 1000:
                logger.warning(
                    f"⚠️  num_classes={num_classes} 且 K={k} → 分类头参数 "
                    f"{num_classes*k*in_features/1e6:.1f}M（K=1 时仅 "
                    f"{num_classes*in_features/1e6:.1f}M）。类别数如此大且每类"
                    f"样本很少时，K>1 极易退化为记忆化，建议先跑通 K=1 基线。"
                )
        if self.logit_adjust_tau > 0:
            logger.info(f"📊 Logit Adjustment 已启用: tau={self.logit_adjust_tau}")

    def forward(self, feat: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        k = self.num_subcenters
        b = feat.size(0)
        c = self.num_classes

        if self.head_type == "linear":
            logits = F.linear(feat, self.weight)
            return logits if self.bias is None else logits + self.bias

        cosine = F.linear(F.normalize(feat), F.normalize(self.weight))   # (B, C*K)
        cos3 = cosine.view(b, c, k)

        dom: Optional[torch.Tensor] = None
        if self.training and labels is not None:
            idx = torch.arange(b, device=cos3.device)
            if k > 1:
                with torch.no_grad():
                    dom = cos3[idx, labels].argmax(dim=-1)

            # 只有 (y, 主导子中心) 这一个位置承受间隔惩罚
            one_hot = torch.zeros_like(cos3)
            if k > 1:
                one_hot[idx, labels, dom] = 1.0
            else:
                one_hot.scatter_(1, labels.view(-1, 1, 1), 1.0)

            if self.head_type == "cosface":
                cos3 = cos3 - self.m * one_hot
            elif self.head_type == "ldam":
                cos3 = cos3 - self.margin_vec.view(1, -1, 1) * one_hot
            elif self.head_type == "arcface":
                phi = torch.acos(cos3.clamp(-1.0 + 1e-7, 1.0 - 1e-7))
                cos3 = torch.where(one_hot.bool(), torch.cos(phi + self.m), cos3)

            # 目标类的非主导子中心：加性负偏置。
            # 不能用乘性缩放 —— 余弦为负时乘 <1 的系数会让值变大，
            # 再对 K 池化时反而选中那个"没吃间隔"的子中心，间隔等于白加。
            if k > 1 and self.neg_margin > 0:
                non_dom = torch.zeros_like(cos3)
                non_dom[idx, labels] = 1.0
                non_dom[idx, labels, dom] = 0.0
                cos3 = cos3 - self.neg_margin * non_dom

        logits = cos3.reshape(b, c * k) * self.s

        if self.logit_adjust_tau > 0 and (
            labels is not None or self.logit_adjust_in_eval
        ):
            logits = logits + self.la_bias.repeat_interleave(k).unsqueeze(0)

        if k > 1:
            logits = logits.view(b, c, k)
            if self.training and labels is not None and self.subcenter_pool == "logsumexp":
                # 训练期：Sub-center ArcFace 原文的分母形式 Σ_k exp(s·cos)，
                # 即 log 空间下的 logsumexp。所有子中心都参与并收到梯度，
                # 不会出现"一张图抢占一个子中心"的记忆化捷径。
                logits = logits.logsumexp(dim=2)
            else:
                # 推理期：取主导子中心
                logits = logits.max(dim=2).values
        if self.bias is not None:
            logits = logits + self.bias
        return logits

    def extra_repr(self) -> str:  # pragma: no cover
        return (f"in_features={self.in_features}, num_classes={self.num_classes}, "
                f"type={self.head_type}, s={self.s}, m={self.m}, "
                f"K={self.num_subcenters}, tau={self.logit_adjust_tau}")


# ============================================================
# 四、主模型
# ============================================================

class MaxViTv2Classifier(BaseClassifier):
    """
    MaxViT-V2 分类器。

    config 可选项（全部有默认值，未列出的键不影响运行）：
        backbone            : "maxvit_t" | "timm/<name>"，默认 "maxvit_t"
        pretrained          : bool，默认 True
        gray_stem           : bool，默认 False（需与 augmentation.gray_norm 配套）
        pool_type           : "gap" | "gem" | "dual" | "gem_max"，默认 "gem_max"
        use_multiscale      : bool，默认 True
        use_channel_gate    : bool，默认 True
        gate_reduction      : int，默认 16
        feat_dim            : int，默认 512（池化投影维度）
        neck_dim            : int，默认 512
        neck_dropout        : float，默认 0.2
        activation          : "relu" | "gelu" | "silu"，默认 "gelu"
        head_type           : "linear" | "cosine" | "cosface" | "arcface" | "ldam"，默认 "linear"
        margin_scale        : float，默认 30.0
        margin_m            : float，默认 0.35
        num_subcenters      : int，默认 1（>1 开启 Sub-center 抗噪，见 B4）
        subcenter_neg_margin: float，默认 0.5（目标类非主导子中心的**加性**负偏置）
        subcenter_pool      : "logsumexp"（默认，训练期）| "max"（旧行为，勿用）
        logit_adjust_tau    : float，默认 0.0（>0 开启 Logit Adjustment，见 B5）
        logit_adjust_in_eval: bool，默认 True（原文要求训/推同时加，见 B5）
        class_counts        : list[int]，ldam / logit_adjust 需要，由 run_benchmark 注入
        freeze_strategy     : "full" | "frozen" | "partial"
        layer_decay         : float，默认 1.0（=1 时退化为 backbone/head 两组学习率）
        lr_scale_backbone   : float，默认 0.1
        lr_scale_head       : float，默认 1.0

    —— 第二阶段改进（B1~B6，详见 docs/MaxViT-T改进方案.md）——
        num_levels          : int，默认 2。参与融合的 stage 层数（上限 len(stages)）。
                             3 表示把 stage[-3]（28×28）也纳入，更贴近笔画尺度。
        use_strip_pool      : bool，默认 False。B1 条状池化。
        strip_hidden        : int，默认 None（= channels // 8）
        use_stroke_branch   : bool，默认 False。B2 显式 Sobel 笔画分支。
        stroke_dim          : int，默认 256
        stroke_base         : int，默认 32
        stroke_in_size      : int，默认取骨干原生尺寸
        drop_path           : float，默认 None（不改骨干既有设置）。B6 随机深度，
                             建议 0.3~0.5，抑制 31M 参数全量微调的过拟合。
    """

    def __init__(self, num_classes: int, config: dict = None):
        super().__init__(num_classes)
        config = config or {}

        self.backbone_name = config.get("backbone", "maxvit_t")
        pretrained = config.get("pretrained", True)
        self.freeze_strategy = config.get("freeze_strategy", "full")

        self.lr_scale_backbone = float(config.get("lr_scale_backbone", 0.1))
        self.lr_scale_head = float(config.get("lr_scale_head", 1.0))
        self.layer_decay = float(config.get("layer_decay", 1.0))

        # ---- 1) 骨干 ----
        self.backbone, self.native_size, self.backbone_src = _build_backbone(self.backbone_name, pretrained)
        self.stem, self.stages = _locate_stem_and_stages(self.backbone)
        # 保持与 torchvision 一致的模块命名（blocks），方便 param_groups 与日志
        self.n_stages = len(self.stages)

        # ---- 1b) 随机深度（B6）：先于冻结策略设置，冻结与否不影响 p ----
        drop_path = config.get("drop_path", None)
        if drop_path is not None:
            set_stochastic_depth(self.backbone, float(drop_path))

        # ---- 2) 可选灰度 stem 对称化 ----
        if config.get("gray_stem", False):
            symmetrize_stem_for_gray(self.stem)

        # ---- 3) 推断各 stage 通道数（构造期做一次 CPU 前向，与具体 backbone 解耦）----
        stage_dims = self._infer_stage_dims(self.native_size)

        # ---- 4) 池化 / 门控 / 笔画分支 / neck / head ----
        feat_dim = int(config.get("feat_dim", 512))
        neck_dim = int(config.get("neck_dim", 512))

        # 参与融合的 stage：默认取最后 2 级（与旧行为一致），可扩到 3 级
        use_multiscale = bool(config.get("use_multiscale", True))
        num_levels = int(config.get("num_levels", 2 if use_multiscale else 1))
        num_levels = max(1, min(num_levels, len(stage_dims)))
        self.num_levels = num_levels
        pool_dims = stage_dims[-num_levels:]

        self.use_channel_gate = bool(config.get("use_channel_gate", True))
        if self.use_channel_gate:
            self.channel_gate = ChannelGate(pool_dims[-1], reduction=int(config.get("gate_reduction", 16)))
        else:
            self.channel_gate = nn.Identity()

        # B1 条状池化：只作用于最高层（低层分辨率高，条带代价大且语义弱）
        self.use_strip_pool = bool(config.get("use_strip_pool", False))
        if self.use_strip_pool:
            self.strip_pool = StripPooling(pool_dims[-1],
                                           hidden=config.get("strip_hidden", None),
                                           gem_p=float(config.get("gem_p", 3.0)))
        else:
            self.strip_pool = nn.Identity()

        self.pool = MultiLevelPool(
            dims=pool_dims,
            out_dim=feat_dim,
            pool_type=config.get("pool_type", "gem_max"),
            gem_p=float(config.get("gem_p", 3.0)),
        )

        # B2 笔画分支（Sobel 梯度 → 轻量 CNN → GeM）
        self.use_stroke_branch = bool(config.get("use_stroke_branch", False))
        if self.use_stroke_branch:
            self.stroke_branch = StrokeBranch(
                in_size=int(config.get("stroke_in_size", self.native_size)),
                out_dim=int(config.get("stroke_dim", 256)),
                base=int(config.get("stroke_base", 32)),
                gem_p=float(config.get("gem_p", 3.0)),
            )
        else:
            self.stroke_branch = None

        head_in_dim = self.pool.out_dim
        if self.use_stroke_branch:
            head_in_dim += self.stroke_branch.out_dim

        act_map = {
            "relu": nn.ReLU(inplace=True),
            "gelu": nn.GELU(),
            "silu": nn.SiLU(inplace=True),
        }
        activation = config.get("activation", "gelu")
        act_fn = act_map.get(activation, nn.GELU())

        head_type = config.get("head_type", "linear")
        self.head_type = head_type
        neck_layers = [nn.Linear(head_in_dim, neck_dim)]
        # 余弦类头需要负激活值的信息，故不接非线性；线性头保持与 MLPHead 一致
        if head_type == "linear":
            neck_layers += [nn.BatchNorm1d(neck_dim), act_fn]
        else:
            neck_layers += [nn.LayerNorm(neck_dim)]
        neck_dropout = float(config.get("neck_dropout", 0.2))
        if neck_dropout > 0:
            neck_layers.append(nn.Dropout(neck_dropout))
        self.neck = nn.Sequential(*neck_layers)

        # LDAM 与 Logit Adjustment 都需要每类样本数
        counts = config.get("class_counts", None)
        logit_adjust_tau = float(config.get("logit_adjust_tau", 0.0) or 0.0)

        margin_vec = None
        if head_type == "ldam":
            if counts is None:
                raise ValueError(
                    "head_type='ldam' 需要提供 config['class_counts']（每类训练样本数）。"
                    "可用 training.train._infer_class_counts 从 DataLoader 统计得到。"
                )
            from training.losses import ldam_margins  # 延迟导入：避免 models <-> training 循环依赖
            # 未显式给 ldam_max_m 时回落到 margin_m，避免"配置里写了 0.35
            # 实际却按 0.5 跑"这种静默不一致（LDAM 不看 margin_m）。
            margin_vec = ldam_margins(
                counts, num_classes,
                max_m=float(config.get("ldam_max_m",
                                       config.get("margin_m", 0.5))),
                power=float(config.get("ldam_power", 0.25)),
            )
            logger.info(
                f"📐 LDAM 间隔: max={float(margin_vec.max()):.4f}, "
                f"min={float(margin_vec.min()):.4f}"
            )

        if logit_adjust_tau > 0 and counts is None:
            raise ValueError(
                "logit_adjust_tau>0 需要提供 config['class_counts']（每类训练样本数）。"
            )

        self.head = MarginHead(
            neck_dim, num_classes,
            head_type=head_type,
            s=float(config.get("margin_scale", 30.0)),
            m=float(config.get("margin_m", 0.35)),
            margin_vec=margin_vec,
            num_subcenters=int(config.get("num_subcenters", 1)),
            neg_scale=float(config.get("subcenter_neg_scale", 0.5)),
            neg_margin=float(config.get("subcenter_neg_margin", 0.5)),
            subcenter_pool=str(config.get("subcenter_pool", "logsumexp")),
            logit_adjust_tau=logit_adjust_tau,
            logit_adjust_in_eval=bool(
                config.get("logit_adjust_in_eval", True)),
            class_counts=counts,
        )

        self.apply(init_weights)
        # head 的 weight 由 MarginHead 自己 xavier 初始化，这里避免 init_weights 的
        # kaiming_normal 覆盖掉它（kaiming 对 (C, D) 形状同样合法，但尺度不同）
        nn.init.xavier_uniform_(self.head.weight)

        # ---- 5) 冻结策略 ----
        self._apply_freeze(self.freeze_strategy)

        # 注意：这里**不能**写死 "MaxViT-V2"。
        # 该字符串曾误导过一次线上诊断（V3 / V3-lite 跑出来的日志也显示 V2），
        # 排查"哪个变体在跑"时只能看 train.py 进度条里的 model_name。
        # 因此此处只报类名 + 实际生效的配置，不报变体名。
        logger.info(
            f"📸 {type(self).__name__} | backbone={self.backbone_name}"
            f"({self.backbone_src}, {self.native_size}px) "
            f"| stages={self.n_stages} dims={stage_dims} | pool_levels={pool_dims} "
            f"| strip={self.use_strip_pool} stroke={self.use_stroke_branch} "
            f"| gate={self.use_channel_gate} "
            f"| head={head_type}(K={self.head.num_subcenters}, tau={self.head.logit_adjust_tau}) "
            f"| drop_path={drop_path} freeze={self.freeze_strategy}"
        )

    # ------------------------------------------------------------
    # 构造期辅助
    # ------------------------------------------------------------
    @torch.no_grad()
    def _infer_stage_dims(self, size: int) -> List[int]:
        """用一张全零图跑一遍 stem+stages，得到每个 stage 的输出通道数。"""
        was_training = self.backbone.training
        self.backbone.eval()  # 关键：eval 模式下 BN 不会污染 running stats
        try:
            device = next(self.backbone.parameters()).device
            x = torch.zeros(1, 3, size, size, device=device)
            x = self.stem(x)
            dims = []
            for stage in self.stages:
                x = stage(x)
                dims.append(int(x.shape[1]))
            return dims
        finally:
            self.backbone.train(was_training)

    def _apply_freeze(self, freeze_strategy: str) -> None:
        """
        冻结策略（直接操作 stem / stages，不依赖项目原有的正则兜底）：

            "full"      -> 全部可训练
            "frozen"    -> stem + 所有 stage 冻结，仅 pool/gate/neck/head 可训练
            "partial"   -> 仅最后一个 stage + pool/gate/neck/head 可训练
            "partial-N" -> 最后 N 个 stage + pool/gate/neck/head 可训练

        注意：这里刻意不使用 cnn_models.get_freeze_patterns。
        该函数的 MaxViT 兜底规则是 (freeze=[.*], unfreeze=[classifier.*, fc.*])，
        而本模型的骨干分类头已被 _drop_native_head 摘除，
        套用该规则会把 stem/stages 全部冻结且没有任何参数被解冻，
        DDP 下会因"无参数需要梯度"直接崩溃。
        """
        strategy = (freeze_strategy or "full").strip().lower()

        if strategy == "full":
            return

        if strategy == "frozen":
            n_trainable_stages = 0
        elif strategy == "partial":
            n_trainable_stages = 1
        else:
            # 兼容 "partial-2" / "partial_2" 之类的写法
            m = re.fullmatch(r"partial[-_]?(\d+)", strategy)
            if m is None:
                raise ValueError(
                    f"未知的 freeze_strategy: {freeze_strategy!r}。"
                    "可选：'full' / 'frozen' / 'partial' / 'partial-N'。"
                )
            n_trainable_stages = int(m.group(1))

        n_trainable_stages = max(0, min(n_trainable_stages, len(self.stages)))
        first_trainable = len(self.stages) - n_trainable_stages

        for p in self.stem.parameters():
            p.requires_grad = False
        for idx, stage in enumerate(self.stages):
            requires = idx >= first_trainable
            for p in stage.parameters():
                p.requires_grad = requires

        logger.info(
            f"🧊 冻结策略={strategy}：stem 冻结，"
            f"stage 可训练 {n_trainable_stages}/{len(self.stages)} 个"
            + (f"（stage {first_trainable}..{len(self.stages) - 1}）" if n_trainable_stages else "")
        )

    # ------------------------------------------------------------
    # 前向
    # ------------------------------------------------------------
    def forward_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """返回每个 stage 的输出特征图（列表，按分辨率从高到低）。"""
        x = self.stem(x)
        outs = []
        for stage in self.stages:
            x = stage(x)
            outs.append(x)
        return outs

    def _pool_feats(self, x: torch.Tensor, feats: List[torch.Tensor]) -> torch.Tensor:
        """
        把若干 stage 特征图（+ 可选的笔画分支）压成一个向量。

        forward 与 get_features 共用这一段，避免两处逻辑漂移。
        """
        selected = feats[-self.num_levels:]
        top = self.strip_pool(self.channel_gate(selected[-1]))
        selected = list(selected[:-1]) + [top]

        pooled = self.pool(selected)
        if self.use_stroke_branch:
            pooled = torch.cat([pooled, self.stroke_branch(x)], dim=1)
        return pooled

    def forward(self, x: torch.Tensor, labels: torch.Tensor = None) -> torch.Tensor:
        feats = self.forward_features(x)
        pooled = self._pool_feats(x, feats)
        neck = self.neck(pooled)
        return self.head(neck, labels)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """返回池化后的特征（用于检索 / 可视化 / 相似度分析）。"""
        return self._pool_feats(x, self.forward_features(x))

    # ------------------------------------------------------------
    # 优化器分组
    # ------------------------------------------------------------
    def get_param_groups(self, lr_scale_backbone=None, lr_scale_head=None, **_ignored):
        """
        分层学习率分组。

        layer_decay >= 1.0 时退化为 [backbone, head] 两组（与既有模型完全一致）；
        layer_decay < 1.0 时按 stem → stage0..N-1 逐层递增，头部最高，
        即经典的 Layer-wise Learning Rate Decay（LLRD）。
        """
        if lr_scale_backbone is None:
            lr_scale_backbone = self.lr_scale_backbone
        if lr_scale_head is None:
            lr_scale_head = self.lr_scale_head

        head_params = self._head_param_list()
        groups = [{"params": head_params, "lr_scale": lr_scale_head}]

        if self.layer_decay >= 1.0:
            groups.insert(0, {
                "params": [p for p in self.backbone.parameters()],
                "lr_scale": lr_scale_backbone,
            })
            return groups

        # LLRD：stem 最低，最后一个 stage 最高
        trunk_groups = [list(self.stem.parameters())]
        for stage in self.stages:
            trunk_groups.append(list(stage.parameters()))

        n = len(trunk_groups)
        for i, params in enumerate(trunk_groups):
            if not params:
                continue
            groups.insert(len(groups) - 1, {
                "params": params,
                "lr_scale": lr_scale_backbone * (self.layer_decay ** (n - 1 - i)),
            })

        return groups

    def _head_param_list(self) -> List[nn.Parameter]:
        mods = [self.pool, self.channel_gate, self.strip_pool, self.neck, self.head]
        if self.use_stroke_branch:
            mods.append(self.stroke_branch)
        out: List[nn.Parameter] = []
        for m in mods:
            out.extend(list(m.parameters()))
        return out

    # ------------------------------------------------------------
    # 渐进式解冻（配合 config 的 unfreeze_epoch）
    # ------------------------------------------------------------
    def unfreeze_from(self, stage_index: int) -> None:
        """
        解冻第 stage_index 个 stage 及其之后的所有 stage（stage_index<0 表示解冻 stem）。
        用于"先训头、再逐层解冻"的两阶段微调。
        """
        if stage_index < 0:
            for p in self.stem.parameters():
                p.requires_grad = True
        for idx, stage in enumerate(self.stages):
            if idx >= stage_index:
                for p in stage.parameters():
                    p.requires_grad = True
        logger.info(f"🔓 MaxViT-V2 已解冻 stage>={stage_index}（stem={'是' if stage_index < 0 else '否'}）")

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True
        logger.info("🔓 MaxViT-V2 已全量解冻")
