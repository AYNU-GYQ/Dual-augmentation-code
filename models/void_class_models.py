"""
models/void_class_models.py
===========================
针对「仅训练类（void class）」问题的三个方案所对应的**模型封装**。

⚠️ 本文件是纯新增文件，不改动 models/ 下任何既有类的一行代码，
   也不改动 training/train.py —— 原模型（MultiBackboneClassifier / MaxViTClassifier）
   与原始结果完全不受影响。

方案对照
--------
                     训练期输出空间   训练期损失的样本          推理期输出空间
    基线              6650            全部 118,359 张           6650（含 48% 死通道）
    方案 1            6650            全部 118,359 张           屏蔽 → 3447
    方案 2            6650            全部（void 类权重 <1）     屏蔽 → 3447
    方案 3            3447            仅可评测类的 ~70,314 张    3447
                                     + 全部样本做 SupCon 负样本

三个类
------
    EvalMaskedFusion   方案 1/2：多骨干融合 + 推理期 logits 掩码
    EvalMaskedMaxViT   方案 1/2：MaxViT-T 单骨干版本（用于公平对比基线）
    SupConFusionClassifier  方案 3：分类头缩到可评测类 + 对比投影头（融合骨干）
    SupConMaxViTClassifier  方案 3：单骨干版本（与融合版训练/测试口径逐位对齐）

为什么 SupCon 的投影头要"嵌进" classifier
-----------------------------------------
MultiBackboneClassifier.get_param_groups() 按参数名前缀分组：
    parts[0] == "classifier"  → 分类头组（lr_scale_head，默认 1.0）
    else                      → 骨干组（lr_scale_backbone，config 默认 0.1）
如果投影头写成平级的 self.proj_head，它会被静默归进**骨干组**，学习率被连乘 0.1
（config.yaml 的 lr_scale_backbone=0.1），等于把新增的头冻住。
所以这里把它挂成 classifier.proj，参数名形如 classifier.proj.0.weight，
自动享受既有的分类头分组逻辑 —— 不需要重写 get_param_groups，也不可能与父类漂移。
"""
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.multi_backbone_fusion import MultiBackboneClassifier
from models.modern_cnns import MaxViTClassifier

logger = logging.getLogger(__name__)


# ============================================================
# 公共：评测期掩码
# ============================================================
class EvalMaskMixin:
    """
    给任意 BaseClassifier 子类加一层"推理期屏蔽不可评测类"的能力。

    触发条件严格限定为 `not self.training`（由 model.eval() 设置），
    因此：
      * 训练期完全不生效 —— 6650 类照常学习；
      * 验证 / 测试 / TTA 一律生效 —— 这些场合 model 都处于 eval 模式，
        不需要改 training/train.py 的一行代码。
    """

    def _init_eval_mask(self, num_classes, eval_mask=None, enabled=True):
        n = int(num_classes)
        if eval_mask is None:
            mask = torch.ones(n, dtype=torch.bool)
        else:
            mask = torch.as_tensor(eval_mask, dtype=torch.bool).clone()
            if mask.numel() != n:
                # 掩码与分类头维度不一致 = 屏蔽位置整体错位，会把正确类别屏蔽掉，
                # 而且没有任何运行时报错，只能靠这里拦下来。
                raise ValueError(
                    f"评测掩码长度 {mask.numel()} 与分类头类别数 {n} 不一致"
                )
            if not bool(mask.any()):
                raise ValueError("评测掩码全为 False：没有任何类允许被预测")
        # 注册为 buffer：会随 model.to(device) 一起搬设备，也会进 state_dict。
        self.register_buffer("eval_mask", mask, persistent=True)
        self.eval_mask_enabled = bool(enabled)
        n_blocked = int((~mask).sum())
        logger.info(
            f"🎭 评测掩码: 允许 {int(mask.sum())} 类 / 屏蔽 {n_blocked} 类"
            f"（仅在 model.eval() 下生效，训练期不受影响）"
        )

    def apply_eval_mask(self, logits):
        """推理期把不可评测类的 logits 压到 dtype 最小值。"""
        if self.training or not self.eval_mask_enabled:
            return logits
        mask = self.eval_mask.to(device=logits.device, dtype=torch.bool).view(1, -1)
        if mask.size(1) != logits.size(1):
            raise ValueError(
                f"评测掩码长度 {mask.size(1)} 与 logits 类别数 {logits.size(1)} 不一致")
        return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)


def build_margin_head(head_type, in_dim, num_classes, cfg):
    """head_type != linear 时构造 MarginHead；linear 返回 None（沿用父类 MLPHead）。"""
    head_type = str(head_type or "linear").lower()
    if head_type == "linear":
        return None
    from models.maxvit_v2 import MarginHead
    return MarginHead(
        in_features=in_dim,
        num_classes=num_classes,
        head_type=head_type,
        s=float(cfg.get("margin_scale", 30.0)),
        m=float(cfg.get("margin_m", 0.35)),
        num_subcenters=int(cfg.get("num_subcenters", 1)),
        neg_margin=float(cfg.get("subcenter_neg_margin", 0.5)),
        subcenter_pool=str(cfg.get("subcenter_pool", "logsumexp")),
        logit_adjust_tau=float(cfg.get("logit_adjust_tau", 0.0)),
        margin_vec=cfg.get("margin_vec", None),
    )


# ============================================================
# 方案 1 / 2：多骨干融合
# ============================================================
class EvalMaskedFusion(EvalMaskMixin, MultiBackboneClassifier):
    """
    方案 1：训练期 6650 类全参与，推理期屏蔽 3203 个不可评测类。

    单调性说明（为什么它一定不亏）：
        同一个 checkpoint 下，真实标签永远落在"可评测类"里。argmax 如果本来就落在
        可评测类，加掩码后结果不变；如果落在被屏蔽的类里（必错），掩码后会在剩余的
        可评测类里重新取最大 —— 有可能变对，不可能变错。
        因此对同一份权重，加掩码后的 val/test 准确率 ≥ 不加掩码。
    """

    def __init__(self, num_classes: int, config: dict = None):
        config = dict(config or {})
        super().__init__(num_classes, config)
        self.head_type = str(config.get("head_type", "linear")).lower()

        head = build_margin_head(self.head_type, self.fuser.in_dim, num_classes, config)
        if head is not None:
            self.classifier = head
            if self.head_type != "linear":
                logger.info(f"📐 MarginHead 已替换 MLPHead: type={self.head_type}")

        self._init_eval_mask(
            num_classes,
            eval_mask=config.get("eval_mask"),
            enabled=bool(config.get("eval_mask_enabled", True)),
        )

    def forward(self, x, labels=None):
        feat = self.fuser([b(x) for b in self.branches])
        if getattr(self, "head_type", "linear") == "linear":
            logits = self.classifier(feat)
        else:
            logits = self.classifier(feat, labels)
        return self.apply_eval_mask(logits)


# ============================================================
# 方案 1 / 2：单骨干基线（用于公平对比）
# ============================================================
class EvalMaskedMaxViT(EvalMaskMixin, MaxViTClassifier):
    """MaxViT-T 单骨干版本，仅加推理期掩码，其余与 10.7 基线完全一致。"""

    def __init__(self, num_classes: int, config: dict = None):
        config = dict(config or {})
        if str(config.get("head_type", "linear")).lower() != "linear":
            logger.warning("⚠️ 单骨干基线暂不支持间隔头，已忽略 head_type")
        super().__init__(num_classes, config)
        self.head_type = "linear"
        self._init_eval_mask(
            num_classes,
            eval_mask=config.get("eval_mask"),
            enabled=bool(config.get("eval_mask_enabled", True)),
        )

    def forward(self, x):
        return self.apply_eval_mask(self.backbone(x))


# ============================================================
# 方案 3：SupCon（分类头缩到可评测类 + 对比投影头）
# ============================================================
class _HeadWithProj(nn.Module):
    """
    把分类头和对比投影头捆在同一个 `classifier` 名字下。

    目的只有一个：让既有的 get_param_groups() 把投影头算进"分类头组"
    （详见文件头注释）。head 可以是 MLPHead 也可以是 MarginHead。
    """

    def __init__(self, head: nn.Module, in_dim: int, proj_dim: int = 128, hidden=None):
        super().__init__()
        self.head = head
        hidden = int(hidden or in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, int(proj_dim)),
        )

    def forward(self, feat):
        """默认走分类头；训练期由 SupConFusionClassifier 直接调 .head / .proj。"""
        return self.head(feat)


class _MaxViTHeadWithProj(nn.Module):
    """
    单骨干版「pre + head + proj」捆束，对应融合版的 _HeadWithProj。

    原生 MaxViT 的 classifier 是 [AdaptiveAvgPool2d, Flatten, LayerNorm,
    Linear, Tanh, head]（前 5 个是"特征预处理"，最后一个是分类头）。
    这里把前 5 个收进 self.pre、分类头收进 self.head、SupCon 投影头收进
    self.proj，整束挂在 backbone.classifier 下，参数名都含 "classifier"，
    自动归入 head 组（get_param_groups 检查 "classifier" in name）。
    """

    def __init__(self, pre_modules, head, proj):
        super().__init__()
        self.pre = nn.Sequential(*pre_modules)
        self.head = head
        self.proj = proj

    def feat_flat(self, feat_map):
        return self.pre(feat_map)

    def forward(self, feat_map):
        return self.head(self.pre(feat_map))


class SupConFusionClassifier(MultiBackboneClassifier):
    """
    方案 3：分类头只有 n_eval（3447）个输出，与 val/test 完全对齐；
    3203 个仅训练类不再拥有分类权重，改为在 SupCon 里充当"形近负样本"。

    输入约定
    --------
        x.dim() == 4 : (B, C, H, W)   —— 普通单视图，返回 (B, n_eval) logits
        x.dim() == 5 : (B, K, C, H, W) —— 同一张图的 K 个视图（训练期 K=2），
                        返回 (logits (B, n_eval), proj (K*B, proj_dim))
                        logits 取第 1 个视图，proj 顺序为 [全部 view0, 全部 view1]

    注意：logits 的行仍按"全部训练样本"给出，其中属于 void 类的行（label >= n_eval）
    在 loss 侧被显式剔除，不参与 CE —— 这正是方案 3 的定义。
    """

    def __init__(self, num_classes: int, config: dict = None):
        config = dict(config or {})
        # num_classes = n_eval（可评测类数）
        super().__init__(num_classes, config)

        self.head_type = str(config.get("head_type", "linear")).lower()
        head = build_margin_head(self.head_type, self.fuser.in_dim, num_classes, config)
        if head is not None:
            self.classifier = head

        in_dim = self.fuser.in_dim
        self.supcon_dim = int(config.get("supcon_dim", 128))
        self.supcon_hidden = int(config.get("supcon_hidden", 256)) or in_dim
        self.classifier = _HeadWithProj(
            self.classifier, in_dim, self.supcon_dim, self.supcon_hidden)
        logger.info(
            f"🔗 SupCon 投影头: {in_dim} → {self.supcon_hidden} → {self.supcon_dim}"
            f"（挂在 classifier.proj 下，与分类头共用 lr_scale_head）")

    # ---------- 前向 ----------
    def _head_logits(self, feat, labels):
        """
        MarginHead 在训练期需要硬标签。void 类样本的标签 >= n_eval，直接送给
        MarginHead 会索引越界 —— 这里临时替换成 0，反正这些行在 loss 侧被整行剔除，
        不会被 CE 看到，因此不影响梯度。
        """
        if getattr(self, "head_type", "linear") == "linear":
            return self.classifier.head(feat)
        if labels is None:
            return self.classifier.head(feat)
        safe = torch.where(labels < self.num_classes, labels,
                           torch.zeros_like(labels))
        return self.classifier.head(feat, safe)

    def forward(self, x, labels=None, return_proj=False):
        if x.dim() == 5:
            b, k = x.size(0), x.size(1)
            # (B,K,C,H,W) -> (K*B,C,H,W)，使 proj 的顺序是 [全 view0, 全 view1]
            stacked = x.view(b, k, *x.shape[2:]).transpose(0, 1).reshape(
                b * k, *x.shape[2:])
            feats = self.fuser([branch(stacked) for branch in self.branches])
            proj = F.normalize(self.classifier.proj(feats), dim=1)
            logits = self._head_logits(feats[:b], labels[:b] if labels is not None else None)
            return logits, proj

        feats = self.fuser([branch(x) for branch in self.branches])
        logits = self._head_logits(feats, labels)
        if return_proj:
            # 单视图也要 proj（原版 SupCon 对照走单视图批次）。
            # 走 forward 而非单独方法，是为了让 nn.DataParallel 也能转发。
            return logits, F.normalize(self.classifier.proj(feats), dim=1)
        return logits

    def project(self, x):
        """
        单视图 (B,C,H,W) → L2 归一化投影特征 (B, proj_dim)。

        用途：原版 SupCon 对照（pos_mode="label"）走的是**单视图**批次，
        forward 的 4 维分支只回 logits 不回 proj，故单独开一个入口；
        各类离线探针脚本（近邻统计 / 视图相似度）也复用它。
        """
        feats = self.fuser([branch(x) for branch in self.branches])
        return F.normalize(self.classifier.proj(feats), dim=1)


# ============================================================
# 方案 3：单骨干 SupCon（与融合版完全对齐口径，仅换骨干）
# ============================================================
class SupConMaxViTClassifier(MaxViTClassifier):
    """
    方案 3 单骨干版：与 SupConFusionClassifier 训练 / 测试口径**逐位对齐**，
    仅把骨干从「MaxViT-T + ConvNeXt-Tiny 融合」换成「MaxViT-T 单骨干」，
    用于公平回答「SupCon 收益是融合模型专属，还是单骨干基线也成立」。

    关键事实（已用真实 torchvision MaxViT 实证，见训练日志）：
        MaxViT 前向 = stem -> blocks -> classifier
        classifier = [AdaptiveAvgPool2d, Flatten, LayerNorm, Linear, Tanh, head]
        其中 head（MLPHead / MarginHead）输入是 (B, 512) 扁平特征，
        512 与融合版 fuser.in_dim 角色一致。
    因此：
        * 单视图 / 评测：self.backbone(x) 直接出 logits，与 MaxViTClassifier 完全一致；
        * 双视图训练：取扁平特征 flat，分别喂分类头（logits）与投影头（proj）。
    pre/head/proj 整束挂在 backbone.classifier 下（参数名形如
    backbone.classifier.head.* / classifier.proj.*），自动归入 head 组
    （get_param_groups 检查 "classifier" in name），不会像平级 self.proj
    那样被静默归进骨干组、lr × 0.1 冻住。
    """
    def __init__(self, num_classes: int, config: dict = None):
        config = dict(config or {})
        # num_classes = n_eval（可评测类数）
        super().__init__(num_classes, config)  # 构造 backbone + classifier[-1]=MLPHead(n_eval)

        self.head_type = str(config.get("head_type", "linear")).lower()
        # 扁平特征维度 = 原生 classifier[:-1] 的输出维度（与分类头输入逐位一致）。
        # 注意：MaxViTClassifier 已把 classifier[-1] 换成 MLPHead，MLPHead 不暴露
        # in_features，因此用一次 dummy 前向读取，比读属性更稳。
        with torch.no_grad():
            _dummy = torch.randn(1, 3, 224, 224)
            in_dim = int(self.backbone.classifier[:-1](
                self._feature_map(_dummy)).shape[1])
        head = build_margin_head(self.head_type, in_dim, num_classes, config)
        # 抽取原生 classifier 的前 5 个预处理模块 + 当前分类头，重组为捆束模块
        pre_modules = list(self.backbone.classifier[:-1].children())
        orig_head = self.backbone.classifier[-1]
        if head is not None:
            orig_head = head

        self.supcon_dim = int(config.get("supcon_dim", 128))
        self.supcon_hidden = int(config.get("supcon_hidden", 256)) or in_dim
        proj = nn.Sequential(
            nn.Linear(in_dim, self.supcon_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(self.supcon_hidden, self.supcon_dim),
        )
        # 整束替换 backbone.classifier：参数名含 "classifier" -> head 组
        self.backbone.classifier = _MaxViTHeadWithProj(pre_modules, orig_head, proj)
        logger.info(
            f"🔗 [单骨干] SupCon 投影头: {in_dim} → {self.supcon_hidden} → {self.supcon_dim}"
            f"（挂在 backbone.classifier.proj 下，与分类头共用 lr_scale_head）")

    # ---------- 特征路径（与 torchvision MaxViT.forward 逐位一致） ----------
    def _feature_map(self, x):
        x = self.backbone.stem(x)
        for blk in self.backbone.blocks:
            x = blk(x)
        return x

    def _feat_flat(self, x):
        """(B,C,H,W) 特征图 -> (B, in_dim) 扁平特征，与分类头输入逐位一致。"""
        return self.backbone.classifier.pre(self._feature_map(x))

    def _head_logits(self, flat, labels):
        head = self.backbone.classifier.head
        if getattr(self, "head_type", "linear") == "linear":
            return head(flat)
        if labels is None:
            return head(flat)
        # void 类样本 label >= n_eval，直接送 MarginHead 会索引越界；
        # 临时替换成 0，反正这些行在 loss 侧被整行剔除，不影响梯度。
        safe = torch.where(labels < self.num_classes, labels,
                           torch.zeros_like(labels))
        return head(flat, safe)

    def forward(self, x, labels=None, return_proj=False):
        if x.dim() == 5:
            b, k = x.size(0), x.size(1)
            # (B,K,C,H,W) -> (K*B,C,H,W)，proj 顺序为 [全 view0, 全 view1]
            stacked = x.view(b, k, *x.shape[2:]).transpose(0, 1).reshape(
                b * k, *x.shape[2:])
            flat = self._feat_flat(stacked)              # (K*B, in_dim)
            proj = F.normalize(self.backbone.classifier.proj(flat), dim=1)
            flat0 = self._feat_flat(stacked[:b])
            logits = self._head_logits(flat0, labels[:b] if labels is not None else None)
            return logits, proj

        flat = self._feat_flat(x)
        logits = self._head_logits(flat, labels)
        if return_proj:
            # 单视图也要 proj（原版 SupCon 对照走单视图批次）；
            # 走 forward 而非单独方法，是为了让 nn.DataParallel 也能转发。
            return logits, F.normalize(self.backbone.classifier.proj(flat), dim=1)
        return logits

    def project(self, x):
        """
        单视图 (B,C,H,W) → L2 归一化投影特征 (B, proj_dim)。
        与 SupConFusionClassifier.project 严格同义（见那里的说明）。
        """
        flat = self._feat_flat(x)
        return F.normalize(self.backbone.classifier.proj(flat), dim=1)
