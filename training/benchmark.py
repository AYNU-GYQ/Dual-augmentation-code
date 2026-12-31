import os
import sys
import json
import re
import argparse
import torch
import torch.distributed as dist
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# 路径引导（ModuleNotFoundError 兜底）
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)

def _ensure_project_root_on_syspath():
    roots_to_try = [_PROJECT_ROOT, os.path.abspath(os.getcwd())]
    for root in list(dict.fromkeys(roots_to_try)):
        if not root or not os.path.isdir(root):
            continue
        has_pkg = all(
            os.path.isdir(os.path.join(root, p)) and
            os.path.exists(os.path.join(root, p, '__init__.py'))
            for p in ('data', 'models', 'utils')
        )
        if not has_pkg:
            continue
        if root not in sys.path:
            sys.path.insert(0, root)
        os.environ.setdefault('OBWX_PROJECT_ROOT', root)
        return root
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)
    return _PROJECT_ROOT

PROJECT_ROOT = _ensure_project_root_on_syspath()

from utils.config import get_config
from utils.seed import set_seed
from data.dataset import get_dataloaders
from models import (
    ResNet18Classifier,
    EfficientNetB3Classifier,
    DenseNet121Classifier,
    ViTClassifier,
    SwinTransformerClassifier,
    ConvNeXtTinyClassifier,
    EfficientNetV2SClassifier,
    MaxViTClassifier,
    MaxViTv2Classifier,
    RegNetY4GFClassifier,
    MobileNetV3LargeClassifier,
    ShuffleNetV2Classifier,
    HybridCNNTransformerClassifier,
    DINOv3ViTClassifier,
    MultiBackboneClassifier,
)
from training.train import (
    train_model, is_main_process, get_safe_name,
    get_rank, get_world_size, is_distributed, _infer_class_counts,
)


# ============================================================
# 训练增强项（EMA / Mixup / TTA / warmup），由模型的 "enhance" 键引用
# ============================================================
ENHANCE_V2 = {
    # MaxViT 含 window/grid attention，微调初期需要 warmup
    "warmup_epochs": 3,
    "warmup_start_factor": 0.01,
    "ema": {"enabled": True, "decay": 0.9995, "warmup_steps": 200},
    # 古文字上 CutMix 可能切掉关键笔画，故以 Mixup 为主
    "mixup": {"enabled": True, "prob": 0.5, "mixup_alpha": 0.4,
              "cutmix_alpha": 0.5, "switch_prob": 0.2},
    # 推理期多尺度 + 小角度旋转（禁用翻转：古文字有方向性）
    "tta": {"enabled": True, "scales": [0.92, 1.0, 1.08],
            "rotations": [-4.0, 0.0, 4.0], "probs": False},
}

# ------------------------------------------------------------------
# 温和版古文字增强（2026-09-07 新增）
#
# 实测证据（同一套模型，只换数据管线）：
#   MaxViT-V2-orig-pipe（原管线）  训练准确率 89.65%  val 91.11%
#   MaxViT-V2         （新管线）  训练准确率 76.77%  val 92.70%
# 新管线确实带来 +1.66pt 的泛化收益，但代价是训练准确率被压低 12.9pt ——
# 说明 config.yaml 当前的增强**过强**：模型连训练集都拟合不了（欠拟合），
# 那点泛化收益是拿"没吃完的容量"换来的，一旦再叠加任何额外正则就会崩（见 V3）。
#
# 本档把各变换概率整体下调，并关掉最伤字形的几项（网格/光学畸变、下采样），
# 在"保留正则收益"和"让模型能拟合"之间取平衡。
# ------------------------------------------------------------------
ANCIENT_MILD = {
    "enabled": True,
    "affine_prob": 0.5, "scale_limit": 0.10, "translate_percent": 0.05,
    "rotate_limit": 6, "shear_limit": 4,
    "perspective_prob": 0.10, "perspective_scale": 0.04,
    "elastic_prob": 0.12, "elastic_alpha": 30, "elastic_sigma": 6,
    "elastic_alpha_affine": 8,
    "grid_distort_prob": 0.0,
    "grid_num_steps": 5, "grid_distort_limit": 0.15,
    "optical_distort_prob": 0.0,
    "optical_distort_limit": 0.08, "optical_shift_limit": 0.05,
    "morph_prob": 0.20, "morph_scale": 2,
    "coarse_dropout_prob": 0.15, "coarse_dropout_max_holes": 2,
    "coarse_dropout_max_size": 20,
    "gridmask_prob": 0.0, "gridmask_ratio": 0.5, "gridmask_rotate": 0,
    "downscale_prob": 0.0, "downscale_min": 0.5, "downscale_max": 0.9,
    "blur_prob": 0.12, "blur_limit": 3,
    "sharpen_prob": 0.12,
    "noise_prob": 0.12, "noise_std_min": 0.01, "noise_std_max": 0.04,
    "stroke_aware_prob": 0.25, "stroke_aware_max_regions": 2,
    "stroke_aware_min_area_ratio": 0.004, "stroke_aware_max_area_ratio": 0.35,
    "stroke_aware_warp_alpha": 4.0, "stroke_aware_warp_sigma": 4.0,
    "stroke_aware_morph_scale": 2, "stroke_aware_dropout_max_ratio": 0.20,
}


MODELS_CONFIG = {
    # ============================================================
    # 经典 CNN（全量微调，保持原有合理配置）
    # ============================================================
    "ResNet18": {
        "class": ResNet18Classifier,
        "config": {
            "freeze_strategy": "full",
            "hidden_dims": [512],
            "dropout_rates": [0.2],
            "activation": "relu",
            "lr_scale_backbone": 0.2,      # 原有配置
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 0.2,      # 关键：必须在 optimizer 中显式声明
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 10, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "EfficientNet-B3": {
        "class": EfficientNetB3Classifier,
        "config": {
            "freeze_strategy": "full",
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "silu",
            "lr_scale_backbone": 0.15,     # 原有配置
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-5,
            "lr_scale_backbone": 0.15,     # 显式声明
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 10, "T_mult": 2, "eta_min": 1e-6, "per_batch": False}
    },
    "DenseNet121": {
        "class": DenseNet121Classifier,
        "config": {
            "freeze_strategy": "frozen",
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "relu",
            "attention_dropout": 0.0,
            "lr_scale_backbone": 0.1,      # 原有配置
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 0.1,      # 显式声明
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 10, "T_mult": 2, "eta_min": 1e-7, "per_batch": True}
    },

    # ============================================================
    # Transformer
    # ============================================================
    "ViT-B/16": {
        "class": ViTClassifier,
        "config": {
            "freeze_strategy": "frozen",
            "hidden_dims": [1024, 512],
            "dropout_rates": [0.3, 0.2],
            "activation": "gelu",
            "lr_scale_backbone": 0.1,      # 原有配置
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 3e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 0.1,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-6, "per_batch": False}
    },
    "Swin Transformer": {
        "class": SwinTransformerClassifier,
        "config": {
            "freeze_strategy": "frozen",   # 保持冻结（已在 cnn_models 中解冻部分 stage）
            "hidden_dims": [1024, 512],
            "dropout_rates": [0.3, 0.2],
            "activation": "gelu",
            "lr_scale_backbone": 0.1,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 3e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 0.1,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-6, "per_batch": False}
    },

    # ============================================================
    # 现代 CNN
    # ============================================================
    "ConvNeXt-Tiny": {
        "class": ConvNeXtTinyClassifier,
        "config": {
            "freeze_strategy": "full",    
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 1.0,      # 显式声明，确保优化器读取
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "EfficientNetV2-S": {
        "class": EfficientNetV2SClassifier,
        "config": {
            "freeze_strategy": "full",      # 全量微调
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 3e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 10, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    # ------------------------------------------------------------------

    "MaxViT-T": {
        "class": MaxViTClassifier,
        "config": {
            "freeze_strategy": "full",      # 全量微调
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    # ------------------------------------------------------------
    # DINOv3 ViT-B/16 骨干（自监督预训练）—— 换掉 MaxViT-T 的 ImageNet 有监督主干。
    #
    # 对照关系：本变体与 "MaxViT-T" **除骨干外逐项对齐**（同 224、同分类头结构、
    # 同 AdamW lr=1e-4 / wd=1e-4、同 CosineWarmRestarts），两者相减即"换骨干的净收益"。
    # 前五轮实验的结构类改动（V2 −2.70 / V3 −16.62 / V4 −1.54）都是负收益，
    # 原因在 6650 类 × 每类 15~18 张的规模撑不起额外随机参数；这里不新增任何参数，
    # 只换预训练来源：DINOv3 是无标签自监督，对线条/形状的结构特征更敏感。
    #
    # 可调项（改 config 即可，无需改代码）：
    #   "freeze_strategy": "full"   -> 全量微调；"partial" 冻结 stem+前 6 block；"frozen" 只训头
    #   "pool_mode":       "cls"    -> 默认；"mean" 对 patch token 取均值；"cls+mean" 两者拼接
    #   "timm_model":      换成 DINOV3_BACKBONES 里的 S / S+ / L
    #   "local_checkpoint" -> 离线权重路径（联网首次下载约 330MB，缓存在 $HF_HOME）
    # ------------------------------------------------------------
    "DINOv3-ViT-B-16": {
        "class": DINOv3ViTClassifier,
        "image_size": 224,
        "config": {
            "timm_model": "vit_base_patch16_dinov3",
            "pretrained": True,               # 自监督权重；离线时改用 local_checkpoint
            "img_size": 224,
            "freeze_strategy": "full",
            "pool_mode": "cls",
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            # 必须与 MaxViT-T 相同：全局 config.yaml 的 lr_scale_backbone 默认是 0.1，
            # 不显式写 1.0 的话骨干学习率会变成 1e-5，那就不是"只换骨干"了。
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    # ============================================================
    # 多骨干特征级融合（models/multi_backbone_fusion.py）
    # ------------------------------------------------------------
    # 特征级融合 = 三个骨干各自算最后一层（或若干中间层）特征图 → GAP 池化 →
    #   投影到同一维度 proj_dim → concat / add / 跨注意力 → 统一 MLPHead。
    #
    # 为什么要做：本项目每类只有 15~18 张，"加结构参数"这条路已被 V2/V3/V4
    # 证伪（−2.70 / −16.62 / −1.54）。多骨干融合不是加结构，而是**换表征来源** ——
    # ConvNeXt 看局部笔画、Swin/MaxViT 看全局布局，两组独立 ImageNet 权重互补，
    # 融合后的判别面比任何单骨干更稳。融合侧新增参数仅 ~3M，符合参数预算纪律。
    #
    # 单变量对照纪律：本组变体与 "MaxViT-T" **除骨干组合外
    # 逐项对齐** —— 同 224 输入、同 hidden_dims [512,256] / dropout [0.2,0.1] /
    # gelu、同 AdamW(1e-4 / wd 1e-4)、同 CosineWarmRestarts(T_0=8, T_mult=2)。
    # 相减即可拿到"多骨干融合"的净收益，不需要再跑任何 ablation。
    #
    # 六个变体的关系：
    #   主实验（concat + levels=last，参数增量最小，推荐先看这三个）
    #     MaxViT+ConvNeXt         : 双骨干
    #     MaxViT+SwinV2           : 双骨干
    #     MaxViT+ConvNeXt+SwinV2  : 三骨干
    #   消融臂（只把 levels 换成 "multi"，取最后 3 个不同分辨率的中间特征）
    #     MaxViT+ConvNeXt-MS      : 同上，多尺度
    #     MaxViT+SwinV2-MS        : 同上，多尺度
    #     MaxViT+ConvNeXt+SwinV2-MS: 同上，多尺度
    #
    # 想换融合方式（concat / add / attention）直接改 config 里的 "fusion"，
    # 不需要改代码；docs/多骨干特征融合方案.md 里有各档的参数量与取舍。
    #
    # ⚠️ 三个坑（都是本项目已经踩过的）：
    #   1. lr_scale_backbone 必须显式写 1.0，否则走 config.yaml 默认值 0.1，
    #      骨干 LR 变 1e-5，"同样的优化条件"这个前提就没了。
    #   2. torchvision 的 builder 会强制 num_classes，直接
    #      `maxvit_t(weights=W, num_classes=0)` 会在 load_state_dict 抛异常；
    #      模型内部已改为自建 trunk + 过滤分类头键名加载，勿在外部再包一层。
    #   3. 三骨干合计 ~86M 参数、前向约 2.7× MaxViT-T，显存/时间开销明显，
    #      建议先跑双骨干，再决定要不要上三骨干。
    # ------------------------------------------------------------
    "MaxViT+ConvNeXt": {
        "class": MultiBackboneClassifier,
        "config": {
            "backbones": ["MaxViT-T", "ConvNeXt-Tiny"],
            "fusion": "concat",
            "levels": "last",
            "proj_dim": 256,
            # 必须显式写 True：加载失败会直接抛错，绝不静默降级成随机初始化
            # （曾经因为 builder(weights=W, num_classes=0) 参数冲突，三个分支全成随机权重）
            "pretrained": True,
            "freeze_strategy": "full",
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 1.0,    # 显式声明，见上方坑位 1
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "MaxViT+SwinV2": {
        "class": MultiBackboneClassifier,
        "config": {
            "backbones": ["MaxViT-T", "SwinV2-T"],
            "fusion": "concat",
            "levels": "last",
            "proj_dim": 256,
            # 必须显式写 True：加载失败会直接抛错，绝不静默降级成随机初始化
            # （曾经因为 builder(weights=W, num_classes=0) 参数冲突，三个分支全成随机权重）
            "pretrained": True,
            "freeze_strategy": "full",
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "MaxViT+ConvNeXt+SwinV2": {
        "class": MultiBackboneClassifier,
        "config": {
            "backbones": ["MaxViT-T", "ConvNeXt-Tiny", "SwinV2-T"],
            "fusion": "concat",
            "levels": "last",
            "proj_dim": 256,
            # 必须显式写 True：加载失败会直接抛错，绝不静默降级成随机初始化
            # （曾经因为 builder(weights=W, num_classes=0) 参数冲突，三个分支全成随机权重）
            "pretrained": True,
            "freeze_strategy": "full",
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    # 多尺度消融臂：唯一差别是 levels="multi"（num_scales=3），
    # 把 14×14 / 7×7 等中间层的特征也一并投影拼接进来。
    "MaxViT+ConvNeXt-MS": {
        "class": MultiBackboneClassifier,
        "config": {
            "backbones": ["MaxViT-T", "ConvNeXt-Tiny"],
            "fusion": "concat",
            "levels": "multi",
            "num_scales": 3,
            "proj_dim": 256,
            # 必须显式写 True：加载失败会直接抛错，绝不静默降级成随机初始化
            # （曾经因为 builder(weights=W, num_classes=0) 参数冲突，三个分支全成随机权重）
            "pretrained": True,
            "freeze_strategy": "full",
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "MaxViT+SwinV2-MS": {
        "class": MultiBackboneClassifier,
        "config": {
            "backbones": ["MaxViT-T", "SwinV2-T"],
            "fusion": "concat",
            "levels": "multi",
            "num_scales": 3,
            "proj_dim": 256,
            # 必须显式写 True：加载失败会直接抛错，绝不静默降级成随机初始化
            # （曾经因为 builder(weights=W, num_classes=0) 参数冲突，三个分支全成随机权重）
            "pretrained": True,
            "freeze_strategy": "full",
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "MaxViT+ConvNeXt+SwinV2-MS": {
        "class": MultiBackboneClassifier,
        "config": {
            "backbones": ["MaxViT-T", "ConvNeXt-Tiny", "SwinV2-T"],
            "fusion": "concat",
            "levels": "multi",
            "num_scales": 3,
            "proj_dim": 256,
            # 必须显式写 True：加载失败会直接抛错，绝不静默降级成随机初始化
            # （曾经因为 builder(weights=W, num_classes=0) 参数冲突，三个分支全成随机权重）
            "pretrained": True,
            "freeze_strategy": "full",
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    # MaxViT-T + 先验校正（post-hoc，仅改 val/test 的 logits，不碰训练）。
    # 依据：训练集每类补齐到 ≥15 张（近均匀），val/test 是自然长尾，
    # 且 6650 类里 3203 类（48.2%）在 val/test 中一张都没有 —— 存在先验漂移。
    # 原理与实测见 training/prior.py；τ 请先用 scripts/prior_sweep.py 在 val 上扫。
    # 合成校准（真实类数/先验/基线 94.1%）显示 τ∈[0.25,0.5] 最优，约 +0.6pt，
    # τ=1（贝叶斯最优）反而略负 —— 因为模型 logits 远比真实后验收敛得尖。
    "MaxViT-T-prior": {
        "class": MaxViTClassifier,
        "config": {
            "freeze_strategy": "full",
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2,
                      "eta_min": 1e-7, "per_batch": False},
        "enhance": {
            "prior_correction": {"enabled": True, "tau": 0.5,
                                 "mode": "raw", "eps_count": 0.05},
        },
    },

    # ------------------------------------------------------------
    # MaxViT-V2：在 MaxViT-T(93.63%) 基础上的改进版
    # 改进点见 docs/MaxViT-T改进方案.md，代码见 models/maxvit_v2.py
    #   A1 摘掉 Tanh 瓶颈分类头   A2 GeM+Max 多尺度池化
    #   A3 通道门控(CCIA 简化版)  A4 余弦间隔分类头(cosface/ldam)
    #   A5 古文字专用增强         A6 LLRD 分层学习率
    #   A7 EMA 权重平均           A8 Mixup 正则
    #   A9 TTA 多尺度+小角度旋转
    # 变体说明：
    #   MaxViT-V2        -> cosface 头（无需类别统计，最稳）
    #   MaxViT-V2-LDAM   -> 标签分布感知间隔头（长尾更明显时优先试）
    #   MaxViT-V2-384    -> timm 原生 384 权重（需 pip install timm）
    # ------------------------------------------------------------
    "MaxViT-V2": {
        "class": MaxViTv2Classifier,
        "config": {
            "backbone": "maxvit_t",        # torchvision 224 权重，无需额外依赖
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "use_multiscale": True,
            "use_channel_gate": True,
            "head_type": "cosface",        # 余弦间隔；改 "ldam" 需配合 class_counts
            "margin_scale": 30.0,
            "margin_m": 0.35,
            "feat_dim": 512,
            "neck_dim": 512,
            "neck_dropout": 0.2,
            "gem_p": 3.0,
            "layer_decay": 0.75,           # LLRD：越靠后的 stage 学习率越高
            "lr_scale_backbone": 1.0,      # 实际由 layer_decay 逐层衰减
            "lr_scale_head": 1.0,
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 5e-2,          # 每类仅 15~20 张，加大权重衰减抑制过拟合
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
        },
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-6, "per_batch": False},
        "enhance": ENHANCE_V2,
    },
    "MaxViT-V2-LDAM": {
        "class": MaxViTv2Classifier,
        "config": {
            "backbone": "maxvit_t",
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "use_multiscale": True,
            "use_channel_gate": True,
            "head_type": "ldam",           # 需要 class_counts，由 run_benchmark 自动注入
            "ldam_max_m": 0.5,
            "ldam_power": 0.25,
            "margin_scale": 30.0,
            "feat_dim": 512,
            "neck_dim": 512,
            "neck_dropout": 0.2,
            "gem_p": 3.0,
            "layer_decay": 0.75,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 5e-2,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
        },
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-6, "per_batch": False},
        "enhance": ENHANCE_V2,
    },
    "MaxViT-V2-384": {
        "class": MaxViTv2Classifier,
        "config": {
            "backbone": "timm/maxvit_tiny_tf_384.in1k",  # 原生 384 预训练，需 timm
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "use_multiscale": True,
            "use_channel_gate": True,
            "head_type": "cosface",
            "margin_scale": 30.0,
            "margin_m": 0.35,
            "feat_dim": 512,
            "neck_dim": 512,
            "neck_dropout": 0.2,
            "gem_p": 3.0,
            "layer_decay": 0.75,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 8e-5,                    # 384 显存/步长大，学习率略降
            "weight_decay": 5e-2,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
        },
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-6, "per_batch": False},
        "enhance": ENHANCE_V2,
    },
    # ------------------------------------------------------------
    # MaxViT-V3：在 V2（cosface + GeM 多尺度 + 通道门控 + LLRD + EMA + TTA）之上
    # 叠加 B 组改进（见 models/blocks.py 与 docs/MaxViT-T改进方案.md）：
    #   B1 条状池化        B2 Sobel 笔画分支
    #   B3 MultiLevelPool  B4 Sub-center 抗噪
    #   B5 Logit Adjustment B6 随机深度可调
    # 下面给出 4 个消融变体，便于定位哪一组合真正带来增益：
    #   MaxViT-V3          -> 全开（不含 384）
    #   MaxViT-V3-sub      -> 仅 Sub-center + LogitAdj，隔离分类头收益
    #   MaxViT-V3-stroke   -> 仅 条状池化 + 笔画分支，隔离结构收益
    #   MaxViT-V3-384      -> 全开 + timm 原生 384 权重 + 384 输入
    # ------------------------------------------------------------
    "MaxViT-V3": {
        "class": MaxViTv2Classifier,
        "config": {
            "backbone": "maxvit_t",
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "num_levels": 3,                 # B3：深/中/浅三层可学习融合
            "use_channel_gate": True,
            "use_strip_pool": True,          # B1
            "use_stroke_branch": True,       # B2
            "stroke_dim": 256,
            "head_type": "arcface",          # A6（cosface 的强间隔版）
            "margin_scale": 30.0,
            "margin_m": 0.35,
            "feat_dim": 512,
            "neck_dim": 512,
            "neck_dropout": 0.2,
            "gem_p": 3.0,
            # B4 子中心：本任务 6650 类、中位每类 15 张，K=3 会让分类头
            # 膨胀到 10.2M 参数（K=1 仅 3.4M）并退化为记忆化，默认关闭。
            "num_subcenters": 1,
            "logit_adjust_tau": 0.5,         # B5：训练集长尾 15~277（18.5x），半校正
            "drop_path": 0.2,                # B6：训练集 11.8 万张，无需 0.4 这么重
            "layer_decay": 0.75,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 6e-2,            # 参数更多，权重衰减略增
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
        },
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-6, "per_batch": False},
        "enhance": ENHANCE_V2,
    },
    "MaxViT-V3-sub": {
        "class": MaxViTv2Classifier,
        "config": {
            "backbone": "maxvit_t",
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "use_multiscale": True,
            "use_channel_gate": True,
            "head_type": "arcface",
            "margin_scale": 30.0,
            "margin_m": 0.35,
            "feat_dim": 512, "neck_dim": 512, "neck_dropout": 0.2,
            "gem_p": 3.0,
            "num_subcenters": 3, "subcenter_neg_scale": 0.5,
            "logit_adjust_tau": 1.0,         # 自动注入 class_counts
            "layer_decay": 0.75,
            "lr_scale_backbone": 1.0, "lr_scale_head": 1.0,
        },
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 5e-2,
                      "lr_scale_backbone": 1.0, "lr_scale_head": 1.0},
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-6, "per_batch": False},
        "enhance": ENHANCE_V2,
    },
    "MaxViT-V3-stroke": {
        "class": MaxViTv2Classifier,
        "config": {
            "backbone": "maxvit_t",
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "num_levels": 3,
            "use_channel_gate": True,
            "use_strip_pool": True,
            "use_stroke_branch": True,
            "stroke_dim": 256,
            "head_type": "cosface",          # 不动分类头，只验证结构收益
            "margin_scale": 30.0, "margin_m": 0.35,
            "feat_dim": 512, "neck_dim": 512, "neck_dropout": 0.3,
            "gem_p": 3.0,
            "layer_decay": 0.75,
            "lr_scale_backbone": 1.0, "lr_scale_head": 1.0,
        },
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 5e-2,
                      "lr_scale_backbone": 1.0, "lr_scale_head": 1.0},
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-6, "per_batch": False},
        "enhance": ENHANCE_V2,
    },
    "MaxViT-V3-384": {
        "class": MaxViTv2Classifier,
        "config": {
            "backbone": "timm/maxvit_tiny_tf_384.in1k",
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "num_levels": 3,
            "use_channel_gate": True,
            "use_strip_pool": True,
            "use_stroke_branch": True,
            "stroke_dim": 256,
            "head_type": "arcface",
            "margin_scale": 30.0, "margin_m": 0.35,
            "feat_dim": 512, "neck_dim": 512, "neck_dropout": 0.3,
            "gem_p": 3.0,
            "num_subcenters": 1,
            "logit_adjust_tau": 0.5,
            "drop_path": 0.2,
            "layer_decay": 0.75,
            "lr_scale_backbone": 1.0, "lr_scale_head": 1.0,
        },
        "optimizer": {"type": "AdamW", "lr": 8e-5, "weight_decay": 5e-2,
                      "lr_scale_backbone": 1.0, "lr_scale_head": 1.0},
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-6, "per_batch": False},
        "enhance": ENHANCE_V2,
        "image_size": 384,                  # 触发 per-model image_size 重载 DataLoader
    },
    "MaxViT-V3-lite": {
        "class": MaxViTv2Classifier,
        # 全开 B1-B6，但把正则全面软化 —— 首轮全开(92.07%)低于基线，
        # 最大嫌疑是 drop_path 0.4 + neck_dropout 0.3 + wd 6e-2 + mixup + LA tau=1.0
        # 叠加导致过正则。本变体只降正则强度，不动结构。
        "config": {
            "backbone": "maxvit_t",
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "num_levels": 3,
            "use_channel_gate": True,
            "use_strip_pool": True,
            "use_stroke_branch": True,
            "stroke_dim": 256,
            "head_type": "arcface",
            "margin_scale": 30.0,
            "margin_m": 0.25,
            "feat_dim": 512, "neck_dim": 512, "neck_dropout": 0.2,
            "gem_p": 3.0,
            "num_subcenters": 1,
            "logit_adjust_tau": 0.5,
            "drop_path": 0.2,
            "layer_decay": 0.75,
            "lr_scale_backbone": 1.0, "lr_scale_head": 1.0,
        },
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 5e-2,
                      "lr_scale_backbone": 1.0, "lr_scale_head": 1.0},
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-6, "per_batch": False},
        "enhance": ENHANCE_V2,
    },
    # ------------------------------------------------------------------
    # 【最重要的对照组】模型用新的 A 组结构，但数据管线完全回到基线那一套：
    #   关闭古文字增强、回到 ImageNet 三通道归一化、resize 而不是 pad_crop。
    # 意义：V2 首轮 92.07% 比基线 93.63% 低 1.56pt，而那一版同时改了
    #   结构 / 灰度归一化 / 古文字增强 / pad_crop / mixup / EMA / TTA，
    #   七八个变量一起动，掉了点也无从归因。
    #   这个变体与 MaxViT-V2 的唯一差别就是数据管线，两者差值即为
    #   "数据管线改动"的净影响；它自己与 93.63% 的差值即为"模型改动"的净影响。
    # ------------------------------------------------------------------
    "MaxViT-V2-orig-pipe": {
        "class": MaxViTv2Classifier,
        "config": {
            "backbone": "maxvit_t",
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "use_multiscale": True,
            "use_channel_gate": True,
            "head_type": "cosface",
            "margin_scale": 30.0,
            "margin_m": 0.35,
            "feat_dim": 512,
            "neck_dim": 512,
            "neck_dropout": 0.2,
            "gem_p": 3.0,
            "layer_decay": 0.75,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
        },
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 5e-2,
                      "lr_scale_backbone": 1.0, "lr_scale_head": 1.0},
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-6, "per_batch": False},
        "enhance": ENHANCE_V2,
        "aug_override": {
            "ancient": {"enabled": False},
            "gray_norm": False,
            "resize_mode": "resize",
        },
    },
    # 训练集长尾 15~277（18.5x），LDAM 按 Δ_j ∝ C/n_j^(1/4) 给少样本类更大间隔。
    # 6650 类里 81% 的原始样本不足 15 张，长尾补偿比子中心更对症。
    "MaxViT-V3-ldam": {
        "class": MaxViTv2Classifier,
        "config": {
            "backbone": "maxvit_t",
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "num_levels": 3,
            "use_channel_gate": True,
            "use_strip_pool": True,
            "use_stroke_branch": True,
            "stroke_dim": 256,
            "head_type": "ldam",             # 自动注入 class_counts
            "margin_scale": 30.0,
            "margin_m": 0.35,
            "feat_dim": 512, "neck_dim": 512, "neck_dropout": 0.2,
            "gem_p": 3.0,
            "num_subcenters": 1,
            "drop_path": 0.2,
            "layer_decay": 0.75,
            "lr_scale_backbone": 1.0, "lr_scale_head": 1.0,
        },
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 5e-2,
                      "lr_scale_backbone": 1.0, "lr_scale_head": 1.0},
        "scheduler": {"type": "cosine", "T_max": 80, "eta_min": 1e-6, "per_batch": False},
        "enhance": ENHANCE_V2,
    },
    # ============================================================
    # V4：回到基线，只做最小增量（2026-09-07，依据三轮实测重新设计）
    #
    # 实测归因（详见 docs/三轮结果归因与V4方案.md）：
    #   V2-orig-pipe − 基线   = −2.70pt   A 组模型改动整体是**负收益**
    #   V2 − V2-orig-pipe     = +1.66pt   新数据管线是**唯一的正收益**
    #   V3 − V2               = −16.62pt  B 组是灾难
    #
    # 根因：三个变体全都处在**欠拟合**状态（V2 训练准确率 76.77% 却 val 92.70%，
    # orig-pipe 89.65% / val 91.11%）。在欠拟合的模型上继续加约束（重 wd、
    # 重间隔、全覆盖 drop_path、子中心、LA）只会更差。
    #
    # V4 的设计原则：
    #   1) 优化配置**完全回到基线**：wd 1e-4、关闭 LLRD、不碰随机深度、无 warmup；
    #   2) 分类头回到基线的线性 MLP（余弦间隔头是最大的嫌疑项）；
    #   3) 只保留"改表征、不改优化目标"的结构项（GeM+Max 池化 / 多级融合 / 门控）；
    #   4) 数据管线用新管线（唯一已验证的正收益），并另给温和档做对照。
    # ============================================================
    "MaxViT-V4": {
        "class": MaxViTv2Classifier,
        "config": {
            "backbone": "maxvit_t",
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "use_multiscale": True,
            "use_channel_gate": True,
            "head_type": "linear",       # 回到基线的线性头，不加余弦间隔
            "feat_dim": 512,
            "neck_dim": 512,
            "neck_dropout": 0.2,
            "gem_p": 3.0,
            "layer_decay": 1.0,          # 关闭 LLRD（与基线一致）
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
        },
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-4,
                      "lr_scale_backbone": 1.0, "lr_scale_head": 1.0},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2,
                      "eta_min": 1e-7, "per_batch": False},
        # 不给 enhance：与基线一致，只吃 config.yaml 全局的 mixup / EMA / TTA
    },
    # V4 + 弱化到几乎可忽略的余弦间隔。
    # 基线的 s/m 从未存在过；V2 的 s=30 / m=0.35 意味着目标类 logit 被减 10.5，
    # 在 6650 类（每类只占极小角度空间）下这是极难满足的约束。
    # 这里取 s=16 / m=0.05（目标 logit 仅减 0.8），只做温和的类间推挤。
    "MaxViT-V4-margin": {
        "class": MaxViTv2Classifier,
        "config": {
            "backbone": "maxvit_t",
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "use_multiscale": True,
            "use_channel_gate": True,
            "head_type": "cosface",
            "margin_scale": 16.0,
            "margin_m": 0.05,
            "feat_dim": 512,
            "neck_dim": 512,
            "neck_dropout": 0.2,
            "gem_p": 3.0,
            "layer_decay": 1.0,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
        },
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-4,
                      "lr_scale_backbone": 1.0, "lr_scale_head": 1.0},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2,
                      "eta_min": 1e-7, "per_batch": False},
    },
    # V4 + 温和增强：隔离"增强强度"这一变量。
    # V2 vs V2-orig-pipe 显示新管线 +1.66pt，但训练准确率掉 12.9pt，
    # 说明当前增强过重。本变体验证"降强度后泛化收益能否保住、拟合能否回来"。
    "MaxViT-V4-mild": {
        "class": MaxViTv2Classifier,
        "config": {
            "backbone": "maxvit_t",
            "freeze_strategy": "full",
            "pool_type": "gem_max",
            "use_multiscale": True,
            "use_channel_gate": True,
            "head_type": "linear",
            "feat_dim": 512,
            "neck_dim": 512,
            "neck_dropout": 0.2,
            "gem_p": 3.0,
            "layer_decay": 1.0,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
        },
        "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-4,
                      "lr_scale_backbone": 1.0, "lr_scale_head": 1.0},
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2,
                      "eta_min": 1e-7, "per_batch": False},
        "aug_override": {"ancient": ANCIENT_MILD},
    },
    # 复现基线用：原生 MaxViTClassifier + 原始数据管线 + 关闭本次新加的
    # no_decay 分组（行为与 93.63% 那次完全一致）。
    # 用途：确认基线在当前代码下可复现，再拿它当减法的被减数。
    "MaxViT-T-orig-pipe": {
        "class": MaxViTClassifier,
        "config": {
            "freeze_strategy": "full",
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0,
            "no_decay_groups": False,     # 复现旧行为
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2,
                      "eta_min": 1e-7, "per_batch": False},
        "aug_override": {
            "ancient": {"enabled": False},
            "gray_norm": False,
            "resize_mode": "resize",
        },
    },
    "RegNetY-4GF": {
        "class": RegNetY4GFClassifier,
        "config": {
            "freeze_strategy": "full",      # 全量微调（即使回退到 400MF 也适用）
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 3e-4,                     # 提高学习率
            "weight_decay": 1e-4,
            "lr_scale_backbone": 1.0,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 10, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },

    # ============================================================
    # 轻量级模型（全量微调）
    # ============================================================
    "MobileNetV3-Large": {
        "class": MobileNetV3LargeClassifier,
        "config": {
            "freeze_strategy": "full",
            "hidden_dims": [256, 128],
            "dropout_rates": [0.2, 0.1],
            "activation": "relu",
            "lr_scale_backbone": 0.2,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 0.2,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },
    "ShuffleNetV2": {
        "class": ShuffleNetV2Classifier,
        "config": {
            "freeze_strategy": "full",
            "hidden_dims": [256, 128],
            "dropout_rates": [0.2, 0.1],
            "activation": "relu",
            "lr_scale_backbone": 0.2,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_backbone": 0.2,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    },

    # ============================================================
    # 混合模型
    # ============================================================
    "Hybrid-CNN-Transformer": {
        "class": HybridCNNTransformerClassifier,
        "config": {
            "cnn_backbone": "resnet18",
            "transformer_dim": 512,
            "num_heads": 8,
            "num_layers": 2,
            "dropout": 0.1,
            "freeze_strategy": "frozen",
            "use_cls_token": True,
            "pool_type": "cls",
            "hidden_dims": [512, 256],
            "dropout_rates": [0.2, 0.1],
            "activation": "gelu",
            "lr_scale_cnn": 0.1,
            "lr_scale_transformer": 0.5,
            "lr_scale_head": 1.0
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "lr_scale_cnn": 0.1,
            "lr_scale_transformer": 0.5,
            "lr_scale_head": 1.0
        },
        "scheduler": {"type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2, "eta_min": 1e-7, "per_batch": False}
    }
}


def get_trained_models(config):
    """检测已训练的模型"""
    trained = set()
    model_dir = config['output']['model_save_path']
    if not os.path.exists(model_dir):
        return trained
    saved_files = [f for f in os.listdir(model_dir) 
                   if f.startswith('best_') and f.endswith('.pth')]
    for model_key in MODELS_CONFIG.keys():
        safe_name = get_safe_name(model_key)
        if f"best_{safe_name}.pth" in saved_files:
            trained.add(model_key)
            if is_main_process():
                print(f"  ✅ {model_key} already trained")
    return trained


def generate_report(results, config):
    """生成报告（仅主进程执行）"""
    if not results or not is_main_process():
        return

    results_path = config['output']['results_path']
    results_sorted = sorted(results, key=lambda x: x['test_accuracy'], reverse=True)

    df = pd.DataFrame([{
        'Model': r['model_name'],
        'Test_Accuracy': f"{r['test_accuracy']:.2f}",
        'Best_Val_Accuracy': f"{r['best_val_accuracy']:.2f}",
        'Precision': f"{r['precision']:.4f}",
        'Recall': f"{r['recall']:.4f}",
        'F1_Score': f"{r['f1_score']:.4f}"
    } for r in results_sorted])

    df.to_csv(os.path.join(results_path, 'benchmark_summary.csv'), index=False)

    detailed = {
        'dataset': config['dataset']['name'],
        'dataset_version': config['dataset']['version'],
        'model_results': results,
        'training_config': config['training']
    }
    with open(os.path.join(results_path, 'detailed_results.json'), 'w') as f:
        json.dump(detailed, f, indent=2)

    print("\n" + "=" * 60)
    print("Model Ranking")
    print("=" * 60)
    for i, r in enumerate(results_sorted):
        print(f"{i + 1}. {r['model_name']}: {r['test_accuracy']:.2f}% (F1: {r['f1_score']:.4f})")

    plt.figure(figsize=(14, 10))
    colors = plt.cm.tab20.colors

    for i, r in enumerate(results):
        if r.get('val_accuracies'):
            label = r['model_name']
            color = colors[i % len(colors)]
            plt.plot(r['val_accuracies'], label=label, linewidth=2, color=color)

    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Validation Accuracy (%)', fontsize=14)
    plt.title('Validation Accuracy Curves - All Models', fontsize=16)

    plt.legend(
        bbox_to_anchor=(0.98, 0.02),
        loc='lower right',
        ncol=2,
        fontsize=11,
        framealpha=0.92,
        edgecolor='gray'
    )

    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_path, 'validation_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nResults saved to: {results_path}")


def run_benchmark(models_to_run=None, skip_trained=True, epochs=None):
    """运行基准测试"""
    # 在创建 DataLoader 前初始化分布式
    if 'LOCAL_RANK' in os.environ:
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')

    rank = get_rank()
    world_size = get_world_size()
    is_dist = is_distributed()
    is_main = is_main_process()
    
    if is_main:
        print("=" * 60)
        if is_dist:
            print(f"OBWX Benchmark (DDP Mode, rank={rank}, world_size={world_size})")
        else:
            print("OBWX Benchmark (Single GPU Mode)")
        print("=" * 60)

    config = get_config()

    # 训练轮数：默认取 config.yaml；命令行 --epochs 可临时覆盖。
    #
    # ⚠️ 2026-09-11 实测：80 轮必须在 CosineWarmRestarts(T_0=8, T_mult=2) 的
    #    **重启周期中间**停下 —— 周期边界是 8 / 24 / 56 / 120，第 80 轮时
    #    学习率仍有峰值的 71%（7.14e-5），根本没退火；同时 val 在最后 10 轮
    #    还在往上爬（93.75 → 94.32），最优 checkpoint 落在最后一轮。
    #    两者共同说明 80 轮是**欠训练**，不是过拟合。
    #    想让余弦真正退火到 eta_min，轮数必须落在周期边界：120（不要 150 ——
    #    第 149 轮会进入下一个重启周期，学习率又回到峰值的 88%）。
    if epochs:
        config['training']['epochs'] = int(epochs)
        if is_main_process():
            print(f"⏱️  轮数被命令行覆盖为 {epochs}（config.yaml 原始值不影响本次运行）")

    set_seed(config['random_seed'])

    # 同一 benchmark 内可能混用不同输入分辨率的模型（如 MaxViT-V2-384 用 384、
    # 其余用 224）。get_dataloaders 新增了 image_size 覆盖参数，这里按 image_size
    # 做缓存：每个分辨率只建一次 DataLoader，避免反复重建，又保证 384 主干真的吃到
    # 384 的输入（否则静默喂 224 会让高分辨率权重完全浪费）。
    default_img = int(config['augmentation']['train']['image_size'])
    _loader_cache = {}

    def _get_loaders(image_size=None, aug_override=None):
        """
        按 (分辨率, 数据管线) 缓存 DataLoader。

        aug_override 存在的理由：一次只改一个变量才可能归因。
        MaxViT-V2 首轮比基线低 1.56pt，但那一版同时换了模型结构、灰度归一化、
        古文字增强、pad_crop、mixup、EMA、TTA —— 七八个变量一起动，
        结果变差了也不知道是谁的锅。用 aug_override 让某个变体跑"原始管线"，
        就能把"模型改动"和"数据管线改动"的影响彻底分开。
        """
        img = int(image_size or default_img)
        key = (img, json.dumps(aug_override, sort_keys=True) if aug_override else "")
        if key not in _loader_cache:
            if aug_override:
                import copy
                cfg_i = copy.deepcopy(config)
                cfg_i['augmentation'].update(copy.deepcopy(aug_override))
            else:
                cfg_i = config
            _loader_cache[key] = get_dataloaders(
                cfg_i, rank=rank, world_size=world_size, image_size=img)
        return _loader_cache[key]

    train_loader, val_loader, test_loader, num_classes = _get_loaders()

    if is_main:
        print(f"Classes: {num_classes}, Epochs: {config['training']['epochs']}")
        print(f"Steps per epoch: {len(train_loader)}")

    all_models = list(MODELS_CONFIG.keys())
    if models_to_run:
        all_models = [m for m in all_models if m in models_to_run]
    if skip_trained:
        trained = get_trained_models(config)
        all_models = [m for m in all_models if m not in trained]

    if not all_models:
        if is_main:
            print("\n✅ All models already trained. Nothing to do.")
        return

    if is_main:
        print(f"\n📋 Models to train ({len(all_models)}):")
        for m in all_models:
            print(f"  🏃 {m}")

    # 每类样本数：LDAM 间隔 / Logit Adjustment 需要，只统计一次后复用
    class_counts = None

    results = []
    for model_name in tqdm(all_models, desc="Training", disable=not is_main):
        cfg = MODELS_CONFIG[model_name]
        model_cfg = dict(cfg.get("config", {}) or {})

        # 按模型自己的 image_size + 数据管线取对应 DataLoader（缓存命中则复用）
        _tl, _vl, _ttl, _nc = _get_loaders(cfg.get("image_size", default_img),
                                           cfg.get("aug_override"))

        # head_type='ldam' 或 启用了 logit_adjust_tau 都需要每类训练样本数
        _needs_counts = (
            model_cfg.get("head_type") == "ldam"
            or float(model_cfg.get("logit_adjust_tau", 0) or 0) > 0
        )
        if _needs_counts and model_cfg.get("class_counts") is None:
            if class_counts is None:
                class_counts = _infer_class_counts(_tl, num_classes)
            if class_counts is None:
                if is_main:
                    print("⚠️ 无法统计类别样本数（dataset 缺少 .samples），"
                          "LDAM 退化为 CosFace（m=0.35），Logit Adjustment 关闭")
                if model_cfg.get("head_type") == "ldam":
                    model_cfg["head_type"] = "cosface"
                    model_cfg["margin_m"] = 0.35
                model_cfg["logit_adjust_tau"] = 0.0
            else:
                model_cfg["class_counts"] = class_counts
                if is_main:
                    print(f"📊 类别样本数：{len(class_counts)} 类，"
                          f"min={min(class_counts)}, max={max(class_counts)}, "
                          f"均值={sum(class_counts) / len(class_counts):.1f}")

        try:
            model = cfg["class"](num_classes, config=model_cfg)

            # ------------------------------------------------------------------
        except Exception as exc:  # 例如 backbone 需要 timm 但未安装
            if is_main:
                print(f"\n❌ [{model_name}] 构造失败，已跳过：{exc}")
            continue

        result = train_model(
            model=model,
            model_name=model_name,
            train_loader=_tl,
            val_loader=_vl,
            test_loader=_ttl,
            config=config,
            optimizer_config=cfg["optimizer"],
            scheduler_config=cfg.get("scheduler"),
            enhance=cfg.get("enhance")
        )

        if result and is_main:
            results.append(result)
            result_path = os.path.join(
                config['output']['results_path'],
                f"result_{get_safe_name(model_name)}.json"
            )
            with open(result_path, 'w') as f:
                json.dump(result, f, indent=2)

    if is_main:
        generate_report(results, config)
        print("\n🎉 Benchmark completed!")


def main():
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description='OBWX Benchmark')
        parser.add_argument('--models', nargs='+', help='Models to train')
        parser.add_argument('--retrain', action='store_true', help='Retrain all')
        parser.add_argument('--list', action='store_true', help='List available models')
        parser.add_argument('--epochs', type=int, default=None,
                            help='覆盖 config.yaml 的 training.epochs（如 120）')
        args = parser.parse_args()

        if args.list and is_main_process():
            print("\nAvailable models:")
            for i, name in enumerate(MODELS_CONFIG.keys(), 1):
                print(f"  {i}. {name}")
            return

        run_benchmark(models_to_run=args.models, skip_trained=not args.retrain,
                      epochs=args.epochs)
    else:
        if is_main_process():
            print("\n" + "=" * 60)
            print("🔧 No command-line arguments. Using default model list.")
            print("   To customize: run with --models ModelName1 ModelName2")
            print("   To force retrain: run with --retrain")
            print("=" * 60)

        default_models = list(MODELS_CONFIG.keys())
        run_benchmark(models_to_run=default_models, skip_trained=True)


if __name__ == "__main__":
    main()
