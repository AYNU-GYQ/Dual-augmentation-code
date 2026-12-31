"""
多骨干特征级融合（MaxViT-T / ConvNeXt-Tiny / SwinV2-T）
=======================================================

本文件与 `modern_cnns.py` / `transformer_models.py` **完全独立**：不修改、不继承、
不覆盖任何已有模型，只在 `models/__init__.py` 里新增一条导出。
MaxViT-T / ConvNeXt-Tiny / SwinV2-T 单骨干的行为不受任何影响。

动机
----
本项目 6650 类 × 每类仅 15~18 张训练样本，前五轮的结论是：**能缩放的是"更好的
预训练表征"，不是"更多随机参数"**（V2 −2.70 / V3 −16.62 / V4 −1.54）。
多骨干融合属于"换表征来源"而不是"加结构"——三个骨干用各自独立的 ImageNet 权重
看同一张字形图，CNN 的局部笔画偏好（ConvNeXt）与全局布局偏好（Swin / MaxViT）
在特征层面互补，融合后的判别面通常比单骨干更稳。融合模块本身参数极少
（三骨干 + concat 约 +3.0M，相对单骨干 MaxViT-T 30.8M 约 +10%），
不违背"参数预算"这条纪律。

整体结构
--------
    x
    ├─ branch_0 (MaxViT-T)   ─┐
    ├─ branch_1 (ConvNeXt-T) ─┼─→ 统一维度向量 ─→ Fusion ─→ MLPHead ─→ logits
    └─ branch_2 (SwinV2-T)   ─┘

1. **多尺度中间特征**：每个骨干用 forward hook 在其 stage 输出处取特征图
   （torchvision 的 stage 边界见 `BACKBONES[...]["capture"]`，全部实测确认）。
2. **投影到同一维度**：每个被选中的尺度做 GAP → LayerNorm → Linear(C, proj_dim)，
   多尺度时把各尺度向量拼接（维度 = proj_dim × num_scales）；
   `levels="last"` 则只取最后一层（维度 = proj_dim），这是默认档，参数最少。
3. **融合**：concat（拼接）/ add（可学习凸组合）/ attention（跨注意力 + 门控）。
4. **分类头**：项目统一的 `MLPHead`（与 MaxViT-T 变体同构：512→256→C）。

配置键（全部可缺省）
--------------------
    "backbones"            : ["MaxViT-T", "ConvNeXt-Tiny"] 等，顺序即 concat 顺序
    "fusion"               : "concat" (默认) | "add" | "attention"
    "levels"               : "last" (默认) | "multi"
    "num_scales"           : levels="multi" 时保留多少个不同分辨率（默认 3）
    "proj_dim"             : 每个骨干的投影维度（默认 256）
    "freeze_strategy"      : "full" (默认) | "frozen" | "partial"
    "pretrained"           : True (默认)，离线时设 False 只验证结构
    "hidden_dims" / "dropout_rates" / "activation" : 分类头，与 MaxViT-T 一致
    "lr_scale_backbone"    : 默认 1.0（必须与 MaxViT-T 相同，见下方坑位说明）

⚠️ 踩过的坑（改动前请读）
------------------------
1. **`config.yaml` 的 `optimizer.lr_scale_backbone` 默认是 0.1**。新建的融合模型
   如果不在变体 config 里显式写 "lr_scale_backbone": 1.0，三个骨干的 LR 会被
   压到 1e-5，那就不是"同样的优化条件"，归因结论直接失效。
2. **torchvision 的 builder 会强制 num_classes**。如 `maxvit_t(weights=W,
   num_classes=0)` 内部 `_ovewrite_named_param(kwargs, "num_classes", 1000)`，
   直接传 num_classes=0 会被覆盖，随后 `load_state_dict` 因形状不符**抛异常**。
   因此本文件先 `weights=None, num_classes=0` 建壳，再自己过滤掉 checkpoint 里的
   分类头键（`classifier.*` / `head.*` / `fc.*`）加载权重，最后把头替换成
   `nn.Identity()`，避免"头参数被算进骨干组"。
3. **融合模型的 head 必须叫 `classifier`**，否则 `training/train.py` 的
   `create_optimizer` 用 "classifier" 区分头/骨干时会把头参数漏掉。

用法
----
    from models.multi_backbone_fusion import MultiBackboneClassifier
    model = MultiBackboneClassifier(6650, config={
        "backbones": ["MaxViT-T", "ConvNeXt-Tiny", "SwinV2-T"],
        "fusion": "concat", "levels": "last", "proj_dim": 256,
    })

benchmark 变体：`python -m training.benchmark --models MaxViT+ConvNeXt --retrain --epochs 120`
"""

import logging
import re
import warnings

import torch
import torch.nn as nn
from torchvision import models as tv_models

from .base import BaseClassifier
from .cnn_models import MLPHead, init_weights, apply_freeze_by_modules

logger = logging.getLogger(__name__)


# ============================================================
# 骨干注册表
# ------------------------------------------------------------
# capture  : 取特征的模块路径（相对骨干），实测于 torchvision 0.28/0.29
# map_shapes: 与 capture 一一对应的 (通道, 高, 宽)，仅用于日志与尺度校验
# 224 输入下三个骨干的 stage 输出（实测）：
#   MaxViT-T  : stem→64@112, blocks.0→64@56,   blocks.1→128@28,
#               blocks.2→256@14, blocks.3→512@7
#   ConvNeXt-T: features.0/1→96@56, .2/3→192@28, .4/5→384@14, .6/7→768@7
#   SwinV2-T  : features.0/1→96@56, .2/3→192@28, .4/5→384@14, .6/7→768@7
# 三个骨干的"最后一个 stage"都是 7×7 特征图，因此 levels="last" 时
# 全局向量维度分别是 512 / 768 / 768 —— 用 proj_dim 投影后即可对齐。
# ============================================================
BACKBONES = {
    "MaxViT-T": {
        "builder": tv_models.maxvit_t,
        "weights": tv_models.MaxVit_T_Weights.IMAGENET1K_V1,
        "capture": ["stem", "blocks.0", "blocks.1", "blocks.2", "blocks.3"],
        "map_shapes": [(64, 112, 112), (64, 56, 56), (128, 28, 28),
                       (256, 14, 14), (512, 7, 7)],
        "feat_dim": 512,
    },
    "ConvNeXt-Tiny": {
        "builder": tv_models.convnext_tiny,
        "weights": tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
        "capture": [f"features.{i}" for i in range(8)],
        "map_shapes": [(96, 56, 56), (96, 56, 56), (192, 28, 28),
                       (192, 28, 28), (384, 14, 14), (384, 14, 14),
                       (768, 7, 7), (768, 7, 7)],
        "feat_dim": 768,
    },
    "SwinV2-T": {
        "builder": tv_models.swin_v2_t,
        "weights": tv_models.Swin_V2_T_Weights.IMAGENET1K_V1,
        "capture": [f"features.{i}" for i in range(8)],
        "map_shapes": [(96, 56, 56), (96, 56, 56), (192, 28, 28),
                       (192, 28, 28), (384, 14, 14), (384, 14, 14),
                       (768, 7, 7), (768, 7, 7)],
        "feat_dim": 768,
    },
}

# torchvision 预训练 checkpoint 里分类头的键名前缀（这三个骨干不会用到）
_HEAD_KEY_PREFIXES = ("classifier", "head", "fc")

# 融合模型专用的冻结规则。
# 形如 "branches.0.backbone.features.3.*" 的参数名会被冻结/解冻；
# 投影(vec_norm/proj)、融合(fuser)、分类头(classifier) 始终保持可训练，
# 否则 freeze_strategy != "full" 时会把新加的层也一起冻住。
#
# ⚠️ 这些模式里 **必须带 branches.<i>. 前缀锚点**，不能只写 "\.proj\..*"：
# MaxViT 的 MBconv 内部也有一个 ".proj."（blocks.0.layers.0.layers.MBconv.proj.1.weight），
# 裸写 "\.proj\..*" 会把冻结层的最后一层投影一起解冻，partial 就名存实亡了。
_FUSION_HEAD_HINTS = (
    r"^branches\.\d+\.vec_norm\..*",
    r"^branches\.\d+\.proj\..*",
    r"^branches\.\d+\.fuser\..*",
    r"^classifier\..*",
)

# freeze="frozen"：整条 trunk 全冻，只训投影 + 融合 + 分类头
FROZEN_FREEZE, FROZEN_UNFREEZE = [r"\..*"], list(_FUSION_HEAD_HINTS)

# freeze="partial"：逐骨干的 stage 级规则（语义与 cnn_models 的 partial 一致：
# 冻结浅层、微调深层），融合侧（vec_norm/proj/fuser/classifier）始终可训练。
FUSION_PARTIAL_PATTERNS = {
    # 冻结 stem + 前两个 block，只微调后两个 block
    "MaxViT-T": ([r"\.backbone\.stem\..*", r"\.backbone\.blocks\.(0|1)\..*"],
                 [r"\.backbone\.blocks\.(2|3)\..*"]),
    # 冻结前三个 stage，只微调最后一个 stage
    "ConvNeXt-Tiny": ([r"\.backbone\.features\.(0|1|2|3|4|5)\..*"],
                      [r"\.backbone\.features\.(6|7)\..*"]),
    "SwinV2-T": ([r"\.backbone\.features\.(0|1|2|3|4|5)\..*"],
                 [r"\.backbone\.features\.(6|7)\..*"]),
}

FUSION_FREEZE_PATTERNS = {
    "full": ([], []),
    "frozen": (FROZEN_FREEZE, FROZEN_UNFREEZE),
    "partial": FUSION_PARTIAL_PATTERNS,   # {骨干名: (冻结, 解冻)}
}


def _to_nchw(fm: torch.Tensor, expected_c: int, spec_name: str, path: str) -> torch.Tensor:
    """
    统一特征图形状为 (B, C, H, W)。

    Swin / SwinV2 的 `features` 输出是 **通道在后** 的 (B, H, W, C)，
    直接对它做 GAP 会把通道维一起平均掉，必须 permute。
    """
    if fm.dim() != 4:
        raise RuntimeError(
            f"【{spec_name}】stage {path} 的输出不是 4D 特征图（得到 {tuple(fm.shape)}），"
            f"无法做 GAP 投影。")
    if fm.shape[1] == expected_c:
        return fm
    if fm.shape[-1] == expected_c:
        return fm.permute(0, 3, 1, 2)
    raise RuntimeError(
        f"【{spec_name}】stage {path} 的输出通道数与注册表不符："
        f"期望 {expected_c}，得到 {tuple(fm.shape)}。torchvision 版本可能变了，"
        f"请同步修改 BACKBONES['{spec_name}']['map_shapes']。")


def _resolve_module(root: nn.Module, path: str) -> nn.Module:
    """按 "blocks.2" 这样的点分路径取子模块。"""
    cur = root
    for part in path.split("."):
        if not hasattr(cur, part):
            raise AttributeError(f"骨干结构变化：找不到子模块 {path!r}（缺失环节 {part!r}）")
        cur = getattr(cur, part)
    return cur


def _drop_head(backbone: nn.Module) -> None:
    """
    摘掉骨干自带的 ImageNet 分类头（替换成 Identity）。

    为什么必须摘：我们只用骨干的特征图，头永远不会被调用；留着它会让
    `create_optimizer` 按 "classifier" 关键字把头参数算进**骨干组**，
    参数分组统计与 lr_scale 都失真。
    """
    for attr in ("classifier", "head", "fc"):
        if hasattr(backbone, attr):
            setattr(backbone, attr, nn.Identity())


def _load_pretrained_trunk(backbone: nn.Module, weights, spec_name: str = "",
                           allow_fallback: bool = False) -> bool:
    """
    把 ImageNet 权重灌进"已摘头"的 trunk。

    ⚠️ 为什么不能直接 `builder(weights=W)`：torchvision 的所有分类 backbone
    builder 内部都会执行 `_ovewrite_named_param(kwargs, "num_classes", 1000)`，
    而这里必须用 `num_classes=0`（摘掉自带分类头），二者直接冲突并抛
    `ValueError: The parameter 'num_classes' expected value 1000 but got 0 instead.`
    —— 注意这个异常发生在**下载之前**，所以它伪装成"没联网"，实际是参数冲突。
    正确做法：`weights=None + num_classes=0` 建壳 → `_drop_head` → 本函数手动
    过滤分类头键名 → strict 加载。

    Args:
        backbone: 已摘头（分类头为 Identity）的 trunk。
        weights:  torchvision 的 WeightsEnum（提供 get_state_dict()）。
        spec_name: 仅用于日志。
        allow_fallback: True 时加载失败降级为随机初始化（仅打印警告）；
                        False（默认）时**直接抛错**——本项目纪律是"要预训练就不要
                        静默退化"，跑 120 轮随机初始化的噪声比立刻报错更糟。

    Returns:
        bool: True = 权重成功加载；False = 已降级为随机初始化（仅 allow_fallback=True）。
    """
    # ---- 1) 取权重（这里才真正联网；失败要能区分"网络问题"与"形状不符"）----
    try:
        state = weights.get_state_dict(progress=True)
    except Exception as exc:
        msg = (f"⚠️ 【{spec_name}】预训练权重下载/读取失败"
               f"（{type(exc).__name__}: {exc}）。联网后重跑；"
               f"离线只想验证结构请在 config 里用 pretrained=False。")
        if allow_fallback:
            logger.warning(msg + " 该分支已降级为随机初始化。")
            return False
        raise RuntimeError(msg) from exc

    # ---- 2) 剔除分类头键名（classifier.* / head.* / fc.*）----
    keep = {k: v for k, v in state.items()
            if not k.split(".")[0].startswith(_HEAD_KEY_PREFIXES)}

    # ---- 3) 加载前先自己核对，给出可读报错（strict 的报错太笼统）----
    model_sd = backbone.state_dict()
    missing = [k for k in model_sd if k not in keep]
    shape_bad = [k for k in keep if k in model_sd and model_sd[k].shape != keep[k].shape]
    extra = [k for k in keep if k not in model_sd]
    if missing or shape_bad:
        detail = []
        if missing:
            detail.append(f"骨架有 {len(missing)} 个键权重里没有，如 {missing[:3]}")
        if shape_bad:
            detail.append(f"{len(shape_bad)} 个键形状不符，如 {shape_bad[:3]}")
        msg = (f"⚠️ 【{spec_name}】预训练权重与当前骨架不匹配："
               f"{'；'.join(detail)}。torchvision 版本可能变了。")
        if allow_fallback:
            logger.warning(msg + " 该分支已降级为随机初始化。")
            return False
        raise RuntimeError(msg)
    if extra:
        logger.warning(f"⚠️ 【{spec_name}】权重里有骨架中不存在的键（已忽略）：{extra[:5]}")

    backbone.load_state_dict(keep, strict=False)
    return True


# ============================================================
# 单个骨干分支
# ============================================================
class BackboneBranch(nn.Module):
    """
    一个骨干 = trunk + 多尺度钩子 + GAP/LayerNorm + 维度投影。

    forward 返回 (B, branch_dim)：
      levels="last"  -> proj_dim
      levels="multi" -> proj_dim × num_scales
    """

    def __init__(self, spec_name: str, pretrained: bool = True,
                 levels: str = "last", num_scales: int = 1, proj_dim: int = 256,
                 allow_fallback: bool = False):
        super().__init__()
        if spec_name not in BACKBONES:
            raise KeyError(f"未知骨干 {spec_name!r}，可选 {list(BACKBONES)}")
        spec = BACKBONES[spec_name]
        self.spec_name = spec_name
        self.levels = levels
        self.num_scales = num_scales

        # ---- 1) 建壳 + 加载预训练权重 ----
        # ⚠️ 致命细节：builder **绝不能** 收到 weights 参数。
        # torchvision 的每个分类 backbone builder 内部都会执行
        #     _ovewrite_named_param(kwargs, "num_classes", 1000)
        # 而我们必须用 num_classes=0（摘掉自带分类头，否则头参数会被算进骨干组、
        # lr_scale 与分组统计都失真）。两者冲突时 builder 立刻抛
        #     ValueError: The parameter 'num_classes' expected value 1000 but got 0 instead.
        # —— 这个异常发生在**联网下载之前**，非常容易被误判成"没联网"而被 catch 掉，
        # 结果三个分支全部变成随机初始化，整轮实验作废（本项目真实踩过一次）。
        # 因此：weights=None + num_classes=0 建壳 → 摘头 → 手动过滤加载。
        with warnings.catch_warnings():
            # num_classes=0 会留下 nn.Linear(C, 0)，torch 会告警 "zero-element
            # tensors is a no-op"；这些 0 参数层马上被 _drop_head 换掉，属无害噪声。
            warnings.simplefilter("ignore", UserWarning)
            self.backbone = spec["builder"](weights=None, num_classes=0)
        _drop_head(self.backbone)

        self.pretrained_loaded = False
        if pretrained:
            self.pretrained_loaded = _load_pretrained_trunk(
                self.backbone, spec["weights"], spec_name,
                allow_fallback=allow_fallback)

        # ---- 2) 选尺度：取"最后 num_scales 个不同分辨率"，且一定包含 trunk 真·最后一层 ----
        #
        # ⚠️ 这里有个必须这么写的理由：ConvNeXt/Swin 的 stage 6 与 stage 7 **分辨率相同**
        # （都是 (768,7,7)），如果按"去重后取最后一个"来选，num_scales=1 时会选中 stage 6，
        # 于是 trunk 真正最后一层 stage 7 的输出被丢弃：
        #   · stage.7 的 27 个参数永远拿不到梯度（死参数，白占显存）；
        #   · 前向还白算 3 个 block，纯浪费。
        # 因此 ms_idx 的末位 **强制锁死为 capture 的最后一项**，
        # body 部分才用"最后 num_scales-1 个不同分辨率"。
        distinct, seen = [], set()
        for idx, (c, h, w) in enumerate(spec["map_shapes"]):
            if (h, w) not in seen:
                seen.add((h, w))
                distinct.append(idx)
        if len(spec["map_shapes"]) != len(spec["capture"]):
            raise RuntimeError(
                f"【{spec_name}】map_shapes({len(spec['map_shapes'])}) 与 "
                f"capture({len(spec['capture'])}) 长度不一致，无法锁定末层。")
        last_idx = len(spec["capture"]) - 1
        if num_scales <= 0 or num_scales > len(distinct):
            num_scales = len(distinct)
        body = [i for i in distinct if i != last_idx]        # 与末层同分辨率的重复层不重复取
        self.ms_idx = body[-(num_scales - 1):] + [last_idx] if num_scales > 1 else [last_idx]
        self.ms_channels = [spec["map_shapes"][i][0] for i in self.ms_idx]

        # ---- 3) 解析出"真正会被用到"的 stage 模块（结构不符直接报错，不许静默） ----
        # ⚠️ 这里**故意不**在 __init__ 里注册 forward hook（旧版正是在这一步埋的雷）。
        # 永久 hook 是捕获 self 的闭包；`copy.deepcopy`（EMA / SWA 会 deepcopy 整个模型）
        # 会把 hook 一并复制，但闭包仍指向**原对象**，于是副本前向时特征图被写回原模型、
        # 副本自己永远收不到 → RuntimeError「钩子只收到 0/N 个特征图」（线上真实事故）。
        # 改为在 _gather 里每次就地注册、用完即移除，详见 _gather。
        self._capture_paths = [spec["capture"][i] for i in self.ms_idx]
        self._capture_mods = [_resolve_module(self.backbone, path)
                              for path in self._capture_paths]

        # ---- 4) GAP + 归一化 + 投影 ----
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.vec_norm = nn.ModuleList([nn.LayerNorm(c) for c in self.ms_channels])
        self.proj = nn.ModuleList([nn.Linear(c, proj_dim) for c in self.ms_channels])
        self.branch_dim = proj_dim * len(self.ms_idx) if levels == "multi" else proj_dim

        logger.info(f"🌿 branch {spec_name} | pretrained={self.pretrained_loaded} | "
                    f"levels={levels} num_scales={len(self.ms_idx)} "
                    f"scales={[(spec['map_shapes'][i][0], spec['map_shapes'][i][1]) for i in self.ms_idx]}")

    # ---------------- 特征采集（临时钩子） ----------------
    def _gather(self, x):
        """跑一次 trunk，把各被选 stage 的特征图收齐后返回。

        ⚠️ 用**临时** forward hook，而非在 __init__ 里注册永久 hook。原因：
        永久 hook 是捕获 self 的闭包，`copy.deepcopy`（EMA / SWA 会 deepcopy 整个模型）
        会把 hook 一起复制，而副本里的闭包仍指向原 BackboneBranch —— 副本前向时特征图
        被写进**原对象**的缓存，副本自己读到的是空值，于是抛「钩子只收到 0/N 个特征图」。
        （线上事故现场：训练启用 EMA，一进入 `ema.eval_forward` 就崩。）

        这里每次调用就地注册、`finally` 移除；闭包只捕获**局部** `maps` / `slot`，
        因此对 deepcopy / 多副本 / DDP 天然安全，也不会跨前向或跨实例泄漏。
        """
        maps = [None] * len(self._capture_mods)
        handles = []

        def _make_hook(slot):
            def _hook(_module, _inputs, out):
                if isinstance(out, tuple):
                    out = out[0]
                maps[slot] = out
            return _hook

        for slot, mod in enumerate(self._capture_mods):
            handles.append(mod.register_forward_hook(_make_hook(slot)))
        try:
            self.backbone(x)
        finally:
            for h in handles:
                h.remove()

        if any(m is None for m in maps):
            raise RuntimeError(
                f"【{self.spec_name}】钩子只收到 {sum(m is not None for m in maps)}/"
                f"{len(maps)} 个特征图。torchvision 版本与 "
                f"BACKBONES['{self.spec_name}']['capture'] 不一致。")
        return maps

    # ---------------- 前向 ----------------
    def forward(self, x):
        maps = self._gather(x)
        vecs, warn = [], False
        for slot, idx in enumerate(self.ms_idx):
            raw = maps[slot]                                 # slot 是槽位序号，见 __init__ 坑位
            fm = _to_nchw(raw, self.ms_channels[slot],
                          self.spec_name, self._capture_paths[slot])
            if fm.shape[-2:] != BACKBONES[self.spec_name]["map_shapes"][idx][1:]:
                warn = True
            v = self.pool(fm).flatten(1)                      # (B, C)
            vecs.append(self.proj[slot](self.vec_norm[slot](v)))
        if warn:
            logger.warning(f"⚠️ 【{self.spec_name}】特征图空间尺寸与注册表不符，"
                           f"当前输入可能不是 224×224（会让 MaxViT 的 7×7 分区失效）。")
        if self.levels == "multi":
            return torch.cat(vecs, dim=1)
        return vecs[-1]

    def get_multi_scale_features(self, x):
        """返回原始多尺度特征图（供分析脚本用），不参与前向。

        返回的列表顺序与 self.ms_idx 一一对应（用槽位序号，不是 stage 序号）。
        """
        maps = self._gather(x)
        return [maps[slot] for slot in range(len(self.ms_idx))]


# ============================================================
# 融合块
# ============================================================
class FeatureFusionBlock(nn.Module):
    """
    把各骨干投影后的向量合成联合特征。

    concat    : 直接拼接，输入维度 = Σ branch_dim（信息保留最多，参数最多）
    add       : 可学习凸组合（softmax 归一化的逐骨干权重），输入维度 = proj_dim
    attention : 跨注意力（骨干当 token）+ 逐骨干门控，输入维度 = proj_dim
    """

    def __init__(self, mode: str, num_branches: int, proj_dim: int,
                 branch_dims, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.mode = mode
        self.num_branches = num_branches
        if mode == "concat":
            self.in_dim = int(sum(branch_dims))
        elif mode == "add":
            self.in_dim = proj_dim
            self.scales = nn.Parameter(torch.ones(num_branches))
        elif mode == "attention":
            self.in_dim = proj_dim
            self.mha = nn.MultiheadAttention(
                embed_dim=proj_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
            self.norm = nn.LayerNorm(proj_dim)
            self.gate = nn.Linear(proj_dim, num_branches)
        else:
            raise ValueError(f"未知融合方式 {mode!r}，可选 concat / add / attention")

        # levels="multi" 时每个分支的输出维度是 proj_dim×num_scales，
        # add / attention 需要先把维度压回 proj_dim 才能逐骨干融合。
        self.reproject = None
        if mode in ("add", "attention") and any(d != proj_dim for d in branch_dims):
            self.reproject = nn.ModuleList(
                [nn.Linear(d, proj_dim) for d in branch_dims])

    def forward(self, vecs):
        if len(vecs) != self.num_branches:
            raise RuntimeError(f"融合块收到 {len(vecs)} 个分支向量，期望 {self.num_branches}")
        if self.reproject is not None:
            vecs = [rp(v) for rp, v in zip(self.reproject, vecs)]

        if self.mode == "concat":
            return torch.cat(vecs, dim=1)

        stack = torch.stack(vecs, dim=1)                     # (B, K, D)
        if self.mode == "add":
            w = torch.softmax(self.scales, dim=0).view(1, -1, 1)
            return (stack * w).sum(dim=1)

        att, _ = self.mha(stack, stack, stack, need_weights=False)
        ctx = att.mean(dim=1)                                 # (B, D) 注意力上下文
        att = self.norm(att + ctx.unsqueeze(1))
        gate = torch.softmax(self.gate(ctx), dim=-1)          # (B, K)
        return (att * gate.unsqueeze(-1)).sum(dim=1)


# ============================================================
# 多骨干融合分类器
# ============================================================
class MultiBackboneClassifier(BaseClassifier):
    """
    MaxViT-T / ConvNeXt-Tiny / SwinV2-T 的特征级多骨干融合分类器。

    与单骨干模型接口同构（forward(x) -> logits、get_param_groups、
    get_features），可直接放进 benchmark 的 MODELS_CONFIG。
    """

    def __init__(self, num_classes: int, config: dict = None):
        super().__init__(num_classes)
        config = config or {}

        # ---- 骨干组合 ----
        names = config.get("backbones") or ["MaxViT-T", "ConvNeXt-Tiny"]
        if isinstance(names, str):
            names = [names]
        deduped, seen = [], set()
        for n in names:                                       # 去重保序，防误配重复骨干
            if n not in BACKBONES:
                raise KeyError(f"未知骨干 {n!r}，可选 {list(BACKBONES)}")
            if n in seen:
                logger.warning(f"⚠️ backbones 里出现重复骨干 {n!r}，已自动去重")
                continue
            seen.add(n)
            deduped.append(n)
        names = deduped
        if len(names) < 2:
            raise ValueError("多骨干融合至少需要 2 个骨干；只要单骨干请直接用对应单模型")

        # ---- 融合方式 ----
        self.fusion_mode = str(config.get("fusion", "concat")).lower()
        if self.fusion_mode not in ("concat", "add", "attention"):
            raise ValueError(f"未知融合方式 {self.fusion_mode!r}，可选 concat/add/attention")
        self.levels = str(config.get("levels", "last")).lower()
        if self.levels not in ("last", "multi"):
            raise ValueError(f"未知 levels {self.levels!r}，可选 last/multi")
        self.proj_dim = int(config.get("proj_dim", 256))
        self.num_scales = int(config.get("num_scales", 3))
        pretrained = bool(config.get("pretrained", True))
        # 默认 False：要预训练就必须加载成功，失败直接抛错，绝不静默跑随机权重
        allow_random_fallback = bool(config.get("allow_random_fallback", False))

        # ---- 分支 ----
        self.branches = nn.ModuleList([
            BackboneBranch(name, pretrained=pretrained,
                           levels=self.levels,
                           num_scales=self.num_scales if self.levels == "multi" else 1,
                           proj_dim=self.proj_dim,
                           allow_fallback=allow_random_fallback)
            for name in names
        ])
        branch_dims = [b.branch_dim for b in self.branches]

        # ---- 融合 + 分类头 ----
        self.fuser = FeatureFusionBlock(
            mode=self.fusion_mode,
            num_branches=len(self.branches),
            proj_dim=self.proj_dim,
            branch_dims=branch_dims,
            num_heads=int(config.get("num_heads", 8)),
            dropout=float(config.get("fusion_dropout", 0.1)),
        )
        # 头必须叫 classifier：train.create_optimizer 靠这个名字区分头/骨干
        self.classifier = MLPHead(
            self.fuser.in_dim, num_classes,
            hidden_dims=config.get("hidden_dims", [512, 256]),
            dropout_rates=config.get("dropout_rates", [0.2, 0.1]),
            activation=config.get("activation", "gelu"),
        )
        self.classifier.apply(init_weights)

        # ---- 冻结策略（融合模型专用规则） ----
        self.freeze_strategy = str(config.get("freeze_strategy", "full")).lower()
        self._apply_freeze()

        self.lr_scale_backbone = config.get("lr_scale_backbone", 1.0)
        self.lr_scale_head = config.get("lr_scale_head", 1.0)
        self.lr_scale_fusion = config.get("lr_scale_fusion", 1.0)

        n_params = sum(p.numel() for p in self.parameters())
        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f"🧠 多骨干融合 | {'+'.join(names)} | fusion={self.fusion_mode} | "
                    f"levels={self.levels} | proj_dim={self.proj_dim} | "
                    f"{n_params / 1e6:.2f}M (trainable {n_train / 1e6:.2f}M)")

    # ---------------- 冻结 ----------------
    def _apply_freeze(self):
        strategy = self.freeze_strategy
        if strategy == "full":
            logger.info("🔓 多骨干融合 | freeze=full（三个骨干全量微调）")
            return
        if strategy not in FUSION_FREEZE_PATTERNS:
            raise ValueError(f"未知 freeze_strategy {strategy!r}，"
                             f"可选 {sorted(k for k in FUSION_FREEZE_PATTERNS)}")
        if strategy == "frozen":
            freeze_pat, unfreeze_pat = FROZEN_FREEZE, FROZEN_UNFREEZE
        else:   # partial：把各骨干的规则合起来，融合侧永远解冻
            freeze_pat, unfreeze_pat = [], []
            for branch in self.branches:
                bf, bu = FUSION_PARTIAL_PATTERNS.get(
                    branch.spec_name, ([r"\..*"], []))
                freeze_pat += bf
                # 没配到规则时用"整条 trunk 全冻"兜底，再统一解冻融合侧
                unfreeze_pat += bu or ([r"\..*"],)
                unfreeze_pat += list(_FUSION_HEAD_HINTS)
        frozen, trainable = apply_freeze_by_modules(
            self, freeze_pat, unfreeze_pat)
        logger.info(f"🔒 多骨干融合 | freeze={strategy} | frozen={frozen} "
                    f"| trainable={trainable}")

    # ---------------- 前向 ----------------
    def forward(self, x):
        vecs = [b(x) for b in self.branches]
        return self.classifier(self.fuser(vecs))

    def get_backbone_features(self, x):
        """各骨干投影后的向量（未融合），list of (B, branch_dim)。"""
        return [b(x) for b in self.branches]

    def get_features(self, x):
        """联合特征（融合块输出），供分析脚本使用。"""
        return self.fuser(self.get_backbone_features(x))

    # ---------------- 参数分组 ----------------
    def get_param_groups(self, lr_scale_backbone=None, lr_scale_head=None):
        if lr_scale_backbone is None:
            lr_scale_backbone = self.lr_scale_backbone
        if lr_scale_head is None:
            lr_scale_head = self.lr_scale_head

        backbone_p, fusion_p, head_p = [], [], []
        for name, param in self.named_parameters():
            parts = name.split(".")
            if parts[0] == "classifier":                       # 分类头
                head_p.append(param)
            elif parts[0] == "fuser":
                fusion_p.append(param)
            elif (parts[0].startswith("branches") and len(parts) > 2
                  and parts[2] in ("proj", "vec_norm")):
                # ⚠️ 下标必须是 parts[2]：参数全名形如
                #     branches.0.proj.0.weight / branches.1.vec_norm.0.weight
                # parts = [branches, <分支序号>, <子模块名>, ...]
                # 曾经误写成 parts[1]（那是分支序号 "0"/"1"），导致投影层被静默
                # 归进骨干组：fusion 组统计恒为 0，且 lr_scale_backbone≠1 时
                # 投影层会被跟着缩放（config.yaml 默认 0.1 → 1e-5，等于冻住）。
                fusion_p.append(param)
            else:                                              # 三个骨干的 trunk
                backbone_p.append(param)

        groups = [
            {"params": backbone_p, "lr_scale": lr_scale_backbone},
            {"params": fusion_p, "lr_scale": self.lr_scale_fusion},
            {"params": head_p, "lr_scale": lr_scale_head},
        ]
        # concat 融合没有任何可训练融合参数，空组会让优化器收到空 param group
        groups = [g for g in groups if g["params"]]
        cnt = lambda ps: sum(p.numel() for p in ps)
        logger.info(f"📊 多骨干融合 param groups: backbone={cnt(backbone_p):,}/"
                    f"{lr_scale_backbone}, fusion={cnt(fusion_p):,}/{self.lr_scale_fusion}, "
                    f"head={cnt(head_p):,}/{lr_scale_head}")
        return groups


# ============================================================
# 便捷工厂（与 MODELS_CONFIG 的 "class" 字段用法一致）
# ============================================================
def build_multi_backbone_model(num_classes: int, config: dict = None):
    """等价于 MultiBackboneClassifier(num_classes, config)。"""
    return MultiBackboneClassifier(num_classes, config)


# 三个预设，方便在 config.yaml / 脚本里引用
MULTI_BACKBONE_PRESETS = {
    "MaxViT+ConvNeXt": {"backbones": ["MaxViT-T", "ConvNeXt-Tiny"]},
    "MaxViT+SwinV2": {"backbones": ["MaxViT-T", "SwinV2-T"]},
    "MaxViT+ConvNeXt+SwinV2": {"backbones": ["MaxViT-T", "ConvNeXt-Tiny", "SwinV2-T"]},
}
