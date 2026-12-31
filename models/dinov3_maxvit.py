"""
DINOv3 ViT-B/16 自监督预训练骨干 + 项目统一分类头
==================================================

本文件与 `modern_cnns.MaxViTClassifier` **完全独立**：不修改、不继承、不覆盖原模型，
只在 `models/__init__.py` 里新增一条导出。原 MaxViT-T 的行为不受任何影响。

动机（见 docs/ 下的归因文档）
----------------------------
前五轮实验反复证明：**加随机参数的结构改动在这个数据规模上是负收益**
（V2 −2.70 / V3 −16.62 / V4 −1.54）。6650 类 × 每类仅 15~18 张训练样本，
能缩放的只有"更好的预训练表征"，而不是"更多可调参数"。

MaxViT-T 用的是 ImageNet-1k **有监督**预训练权重，而本任务是白底黑字的线条型字形，
与自然照片的分布差距很大。DINOv3（Meta 2025）是自监督 vision transformer，
在 ImageNet-1k 无标签数据上训练，其表征对"形状/纹理的结构特征"更敏感，
对线条型字符的迁移效率通常高于同规模的有监督权重。

设计约束
--------
1. **单变量对照**：默认配置与 `MaxViT-T` 逐项对齐——同一 image_size(224)、
   同一分类头结构（hidden [512,256] / dropout [0.2,0.1] / gelu）、
   同一优化器配置（AdamW lr 1e-4 / wd 1e-4 / 无分层学习率缩放）。
   两者相减即可拿到"换骨干"的净收益。
2. **不触碰原模型**：本文件只新增类，不 import 也不覆写 MaxViTClassifier。
3. **离线可验证**：权重下载失败时抛出**可读的错误**并给出修复方式，
   而不是静默退化为随机初始化（随机初始化的 DINOv3 在这种数据规模上必然崩）。

用法
----
    from models.dinov3_maxvit import DINOv3ViTClassifier
    model = DINOv3ViTClassifier(6650, config={
        "timm_model": "vit_base_patch16_dinov3",  # 骨干，默认
        "pretrained": True,                        # 自监督权重，默认
        "img_size": 224,
        "freeze_strategy": "full",                 # full / frozen / partial
        "pool_mode": "cls",                        # cls / mean / cls+mean
    })

benchmark 变体：`python -m training.benchmark --models DINOv3-ViT-B-16 --retrain`
"""

import logging
import os

import torch
import torch.nn as nn
import timm

from .base import BaseClassifier
from .cnn_models import MLPHead, init_weights, apply_freeze_by_modules

logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# 可用骨干
# ------------------------------------------------------------
# 键名仅作可读性提示，真正生效的是 timm 模型名。
# 注意：DINOv3 的 timm 实现来自 Meta 的 DINOv3 权重（hf_hub_id=timm/vit_*_dinov3.*），
# 需要联网首次下载（ViT-B 约 330MB）。
DINOV3_BACKBONES = {
    "ViT-B/16": "vit_base_patch16_dinov3",      # 86M，本项目默认
    "ViT-S/16": "vit_small_patch16_dinov3",     # 22M
    "ViT-S+/16": "vit_small_plus_patch16_dinov3",  # 27M
    "ViT-L/16": "vit_large_patch16_dinov3",     # 305M，显存/算力需求高
}

# timm 的 DINOv3 ViT 参数名前缀（与 torchvision ViT 不同，别照搬旧规则）：
#   patch_embed.proj.* / cls_token / reg_token / blocks.<i>.* / norm.* / head
DINOV3_FREEZE_PATTERNS = {
    # 全量微调（与 MaxViT-T 一致，推荐）
    "full": ([], []),
    # 冻结 stem + 前 6 个 block，只微调后 6 个 block 与分类头
    "partial": (
        [r"patch_embed\..*", r"blocks\.(0|1|2|3|4|5)\..*"],
        [r"blocks\.(6|7|8|9|10|11)\..*", r"classifier\..*"],
    ),
    # 冻结整个骨干，只训练分类头（最少显存，但自监督权重基本浪费）
    "frozen": ([r".*"], [r"classifier\..*"]),
}


def build_dinov3_backbone(timm_name: str = "vit_base_patch16_dinov3",
                          pretrained: bool = True,
                          img_size: int = 224,
                          local_checkpoint: str = None,
                          strict: bool = True):
    """
    构造 DINOv3 骨干（timm，num_classes=0 以摘掉自带分类头）。

    Args:
        timm_name        : timm 模型名，默认 vit_base_patch16_dinov3
        pretrained       : 是否加载自监督预训练权重（默认 True）
        img_size         : 输入边长，默认 224（14×14 patch 网格）
        local_checkpoint : 本地 .pth 路径。给了就**不联网**，从本地读权重。
                           支持两种格式：timm 原生 state_dict，或
                           {"state_dict": {...}} / {"model": {...}} 包裹形式。
        strict           : 本地权重加载时是否严格匹配键名

    Returns:
        timm 骨干（head 为 nn.Identity，输出 768 维特征）

    Raises:
        RuntimeError: 拿不到预训练权重时抛出，附带排查指引。
    """
    kwargs = {"pretrained": False, "num_classes": 0, "img_size": img_size}

    # ---- 路线 A：本地权重（完全离线可用） ----
    if local_checkpoint:
        if not os.path.isfile(local_checkpoint):
            raise RuntimeError(f"local_checkpoint 不存在: {local_checkpoint}")
        backbone = timm.create_model(timm_name, **kwargs)
        state = torch.load(local_checkpoint, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        elif isinstance(state, dict) and "model" in state:
            state = state["model"]
        missing, unexpected = backbone.load_state_dict(state, strict=strict)
        logger.info(f"📦 本地权重加载完成: {local_checkpoint} "
                    f"(missing={len(missing)}, unexpected={len(unexpected)})")
        if unexpected:
            logger.warning(f"  忽略 {len(unexpected)} 个多余键，例如 {unexpected[:3]}")
        return backbone

    # ---- 路线 B：联网下载 ----
    if not pretrained:
        return timm.create_model(timm_name, **kwargs)

    try:
        return timm.create_model(timm_name, pretrained=True, num_classes=0, img_size=img_size)
    except Exception as exc:  # 离线 / 网络异常 / 权重名变更
        raise RuntimeError(
            f"DINOv3 骨干 '{timm_name}' 的预训练权重加载失败：{exc}\n"
            f"  常见原因与修复：\n"
            f"   1. 首次使用需联网下载（ViT-B 约 330MB）。请在有网络的机器上运行，\n"
            f"      权重会自动缓存到 $TORCH_HOME/hub 或 $HF_HOME。\n"
            f"   2. 想离线使用：先把权重下好，然后 config 里指定\n"
            f"      \"local_checkpoint\": \"path/to/dinov3_vitb16.pth\"。\n"
            f"   3. 只想验证结构、不训权重：config 里设 \"pretrained\": false。\n"
            f"   ⚠️ 不要拿随机初始化的 DINOv3 去训练：本任务每类仅 15~18 张样本，\n"
            f"      从零训练 86M 参数模型只会得到接近随机的结果。"
        ) from exc


class DINOv3ViTClassifier(BaseClassifier):
    """
    DINOv3 ViT-B/16 骨干 + 项目统一 MLPHead 分类头。

    与 MaxViTClassifier 的接口保持同构，可直接替换 benchmark 中的 "class"。
    """

    def __init__(self, num_classes: int, config: dict = None):
        super().__init__(num_classes)
        config = config or {}

        # ---- 骨干 ----
        timm_name = config.get("timm_model", DINOV3_BACKBONES["ViT-B/16"])
        img_size = int(config.get("img_size", 224))
        pretrained = bool(config.get("pretrained", True))
        local_ckpt = config.get("local_checkpoint")
        if config.get("backbone") and config["backbone"] != timm_name:
            # 与 maxvit_v2 保持相同的 "timm/<name>" 写法兼容
            timm_name = str(config["backbone"]).split("/", 1)[-1]

        self.backbone = build_dinov3_backbone(
            timm_name=timm_name,
            pretrained=pretrained,
            img_size=img_size,
            local_checkpoint=local_ckpt,
            strict=bool(config.get("strict", True)),
        )

        # ---- 冻结策略 ----
        strategy = str(config.get("freeze_strategy", "full")).lower()
        if strategy not in DINOV3_FREEZE_PATTERNS:
            raise ValueError(
                f"未知的 freeze_strategy: {strategy!r}，可选 {list(DINOV3_FREEZE_PATTERNS)}")
        freeze_pat, unfreeze_pat = DINOV3_FREEZE_PATTERNS[strategy]
        if strategy != "full":
            n_frozen, n_train = apply_freeze_by_modules(self.backbone, freeze_pat, unfreeze_pat)
            logger.info(f"📸 DINOv3-ViT | freeze={strategy} | frozen={n_frozen} | "
                        f"trainable={n_train}")
        else:
            logger.info("📸 DINOv3-ViT | freeze=full（全量微调）")

        # ---- 分类头 ----
        # timm 以 num_classes=0 构造时 head 为 nn.Identity，且没有参数，
        # 因此这里**新建**的 head 必须命名为 "classifier"：
        # training/train.py 的 get_param_groups 用 "classifier" 区分头/骨干。
        feat_dim = getattr(self.backbone, "num_features", None) \
            or getattr(self.backbone, "embed_dim", None)
        if feat_dim is None:
            raise RuntimeError("无法确定 DINOv3 骨干特征维度（既无 num_features 也无 embed_dim）")

        # ---- 池化方式（默认 cls，与 MaxViT-T 单变量对齐） ----
        # 古文字字形不一定居中，token-mean 有时比 CLS 更稳，可按需打开。
        self.pool_mode = str(config.get("pool_mode", "cls")).lower()
        if self.pool_mode not in ("cls", "mean", "cls+mean"):
            raise ValueError(f"未知的 pool_mode: {self.pool_mode!r}")
        head_in_dim = feat_dim * (2 if self.pool_mode == "cls+mean" else 1)

        hidden_dims = config.get("hidden_dims", [512, 256])
        dropout_rates = config.get("dropout_rates", [0.2, 0.1])
        activation = config.get("activation", "gelu")
        self.classifier = MLPHead(
            head_in_dim, num_classes,
            hidden_dims=hidden_dims,
            dropout_rates=dropout_rates,
            activation=activation,
        )
        self.classifier.apply(init_weights)

        self.lr_scale_backbone = config.get("lr_scale_backbone", 1.0)
        self.lr_scale_head = config.get("lr_scale_head", 1.0)

        n_params = sum(p.numel() for p in self.parameters())
        logger.info(f"🏗️  DINOv3-ViT-B/16 | {timm_name} | {img_size}px | "
                    f"feat_dim={feat_dim} | 总参数 {n_params / 1e6:.2f}M")

    # ---------------- 前向 ----------------
    def forward(self, x):
        features = self.backbone(x)                    # (B, 768)，timm 内部已做全局池化
        if self.pool_mode == "cls":
            pooled = features
        elif self.pool_mode == "mean":
            pooled = self._mean_pool_tokens(x)
        else:  # cls+mean
            pooled = torch.cat([features, self._mean_pool_tokens(x)], dim=1)
        return self.classifier(pooled)

    def _mean_pool_tokens(self, x):
        """对 patch token 做均值池化（绕过 timm 自带的 CLS 池化）。

        timm 的 forward_features 返回 (B, 197, 768)，含 cls/reg token + 196 个
        patch token；直接对全部 token 取均值等价于"把所有字块的信息都算进来"，
        对字形不居中的图比 CLS 更稳。
        """
        feats = self.backbone.forward_features(x)
        if feats.dim() == 2:                           # 某些实现已返回池化向量
            return feats
        return feats.mean(dim=1)

    def get_features(self, x):
        """返回骨干特征（768 维），供分析脚本使用。"""
        return self.backbone(x)

    # ---------------- 参数分组 ----------------
    def get_param_groups(self, lr_scale_backbone=None, lr_scale_head=None):
        if lr_scale_backbone is None:
            lr_scale_backbone = self.lr_scale_backbone
        if lr_scale_head is None:
            lr_scale_head = self.lr_scale_head
        backbone_params, head_params = [], []
        for name, param in self.named_parameters():
            # 命名统一走 "classifier.*"，与项目其余模型一致
            if "classifier" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)
        return [
            {"params": backbone_params, "lr_scale": lr_scale_backbone},
            {"params": head_params, "lr_scale": lr_scale_head},
        ]


# ============================================================
# 便捷工厂：与 MODELS_CONFIG 里 "class" 字段的用法一致
# ============================================================
def build_dinov3_model(num_classes: int, config: dict = None):
    """工厂函数，等价于 DINOv3ViTClassifier(num_classes, config)。"""
    return DINOv3ViTClassifier(num_classes, config)
