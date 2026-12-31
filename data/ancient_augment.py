"""
古文字专用数据增强（甲骨文 / 金文 / 战国文字）

背景与动机
----------
data/dataset.py 现有的训练增强只有三件：
    A.Resize(224) → A.Rotate(limit=5, p=0.3) → A.RandomBrightnessContrast(±0.1, p=0.3)
而本项目预处理后的图像是**白底黑字的近二值图**（data/preprocess.py 先 normalize_to_white_black，
再 clean_background 把 >220 的像素直接置 255）。在这种图上：
  * RandomBrightnessContrast 几乎等于恒等变换（二值图没有中间调可抖动）；
  * ±5° 旋转是唯一真正生效的几何扰动，多样性严重不足；
  * 每类只有 15~20 张样本（config.split.min_images_per_class=15），极易过拟合。

因此增强是本项目"性价比最高"的改进杠杆。本模块提供古文字 / 手写体领域被反复验证过的一组
扰动，且全部**保结构**（不破坏字形拓扑与笔画连接关系）：

    1. 弹性形变 / 网格畸变 / 光学畸变 / 透视 —— 模拟刻写与拓印形变（HTR 领域标准件）
    2. 形态学膨胀 / 腐蚀                     —— 模拟笔画粗细差异（刻刀深浅、墨量、磨损）
    3. GridMask / CoarseDropout              —— 模拟拓片残损与遮挡
                                                （npj Herit. Sci. 2026 在 OBI 上用
                                                 Dynamic GridMask 取得 +2.41% 分类精度）
    4. 模糊 / 运动模糊 / 锐化 / 降采样        —— 模拟拓片质量差异与扫描噪声
    5. 加性 / 乘性噪声                        —— 模拟石面风化与墨渗
    6. 保留小角度旋转与轻微剪切（古文字有方向性，全程禁用水平翻转）

兼容性设计
----------
外部算子（ElasticTransform / GridDistortion / Morphology / GridMask / Downscale ...）全部通过
`_add` 做版本兼容探测：类名不存在或参数名因版本漂移而不匹配时，跳过并告警，不会让训练崩掉。
其中**形态学（笔画粗细）**是本项目收益最高的一项，不能依赖外部算子，因此用
`RandomMorphology` 自行实现，保证任何 albumentations 版本都可用。

使用
----
    from data.ancient_augment import build_ancient_transform
    transform = build_ancient_transform(image_size=224,
                                        cfg=config['augmentation'].get('ancient', {}),
                                        gray_norm=True)
"""

import inspect
import logging

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

logger = logging.getLogger(__name__)

_ALB_VER = getattr(A, "__version__", "?")

# ImageNet 三通道均值/方差在通道维上的平均：
# 三通道取相同值 => 灰度图不会被染上随墨色变化的伪彩色。
# 需与 models/maxvit_v2.py 的 gray_stem=true 配套使用。
_GRAY_MEAN = (0.485 + 0.456 + 0.406) / 3.0   # 0.449
_GRAY_STD = (0.229 + 0.224 + 0.225) / 3.0    # 0.226

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

WHITE = 255  # 白底填充：绝不能用 0，否则黑边会被当成笔画

# albumentations >= 2.0 的 fill / borderValue 必须给**逐通道元组**。
#
# 坑（实测 OpenCV + albumentations 2.0.8）：
#   cv2.remap 对多通道图传**标量** borderValue 时，只有第一个通道被填充，
#   其余通道填 0 —— 于是"白填充"实际变成 (255, 0, 0)，在白底黑字图上
#   等于往图里泼了一片纯红/纯黑的伪影。
#   受影响的正是 ElasticTransform / GridDistortion / OpticalDistortion
#   这三个基于 remap 的算子（实测 min 像素 = 0 / 224 / 0）。
#   传 (255, 255, 255) 后实测 min = 255，正常。
#   warpAffine 系（Affine / Perspective）标量与元组都行，但统一用元组更省心。
_WHITE_FILL = (WHITE, WHITE, WHITE)

_MISSING_OPS: set = set()


def _warn_once(key: str, msg: str) -> None:
    if key not in _MISSING_OPS:
        _MISSING_OPS.add(key)
        logger.warning(msg)


def _make(name, **kwargs):
    """
    安全构造一个 albumentations 算子：类不存在或参数名不匹配时返回 None。

    与直接 `cls(**kwargs)` 的关键区别 —— **先做签名校验**：

    albumentations 2.x 对未知参数只发一条 UserWarning 然后**静默丢弃**，
    而本项目是白底黑字图，`Affine(cval=255)` 一旦被丢弃，旋转/仿射产出的
    边界就会被填成 0（黑边），在古文字图上等于凭空造出一堆"笔画"。
    这类错误不会让训练崩，只会让精度悄悄变差，极难排查。

    所以这里宁可返回 None 让调用方走 fallback 变体，也绝不接受
    "参数被吞掉、算子半残" 的实例。
    """
    cls = getattr(A, name, None)
    if cls is None:
        _warn_once(name, f"⚠️ albumentations({_ALB_VER}) 没有 {name}，已跳过该增强。")
        return None
    try:
        sig = set(inspect.signature(cls.__init__).parameters)
    except (TypeError, ValueError):
        sig = None
    if sig is not None and any(k not in sig for k in kwargs):
        return None          # 不告警：交给调用方的 fallback 变体去试
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as exc:
        _warn_once(name, f"⚠️ {name} 参数不兼容（{exc}），已跳过该增强。")
        return None


def _add(ops, name, **kwargs) -> bool:
    """构造算子并追加到 ops；失败返回 False。"""
    t = _make(name, **kwargs)
    if t is None:
        return False
    ops.append(t)
    return True


def _add_any(ops, name, *variants, critical: bool = False) -> bool:
    """
    按优先级依次尝试若干套参数，第一套能构造成功的即被采用。

    用于跨 albumentations 大版本兼容（1.x 与 2.x 的参数名大面积改名：
    cval/mode → fill/border_mode，value/pad_val → fill，
    max_holes/max_height → num_holes_range/hole_height_range …）。

    Args:
        critical: 该算子是否会产生边界填充。True 时若所有变体都失败，
                  打 ERROR 而不是 WARNING —— 因为退化为默认黑填充会污染数据。
    """
    for kw in variants:
        t = _make(name, **kw)
        if t is not None:
            ops.append(t)
            return True
    msg = (f"{'❌' if critical else '⚠️'} {name} 在 albumentations({_ALB_VER}) 下"
           f"没有任何可用的参数组合，已跳过"
           + ("（该算子会产生边界填充，宁可跳过也不能接受默认的黑色填充）" if critical else "")
           + "。")
    _warn_once(name + "|all-variants", msg)
    return False


def _add_any_return(name, *variants, critical: bool = False):
    """
    `_add_any` 的"返回算子对象"版本 —— 供 A.Compose([...]) 内联列表使用
    （那种场景拿不到 ops 列表，只能把返回值塞进列表）。

    所有变体都失败时返回 None；此时**不要用 A.PadIfNeeded 之类的默认值兜底**，
    否则会静默退化成黑填充。调用方应直接跳过该算子。
    """
    for kw in variants:
        t = _make(name, **kw)
        if t is not None:
            return t
    _warn_once(name + "|all-variants",
               f"{'❌' if critical else '⚠️'} {name} 在 albumentations({_ALB_VER}) 下"
               f"没有任何可用的参数组合，已跳过"
               + ("（该算子会产生边界填充，宁可跳过也不能接受默认的黑色填充）"
                  if critical else "") + "。")
    return None


class RandomMorphology(A.ImageOnlyTransform):
    """
    随机形态学膨胀 / 腐蚀 —— 模拟古文字笔画粗细差异。

    在白底黑字图上：
      * 腐蚀（erode）会侵蚀亮区 => 黑笔画变粗（墨多 / 刻痕深）
      * 膨胀（dilate）会扩张亮区 => 黑笔画变细（磨损 / 拓印淡）

    自行实现而不依赖 A.Morphology，是为了在 albumentations 1.3+ 上都能用
    （A.Morphology 直到 1.4.11 才引入，而 requirements.txt 只要求 >=1.3.0）。

    必须在 uint8 域、Normalize 之前使用。
    """

    def __init__(self, scale=(1, 3), always_apply=False, p=0.5):
        # albumentations 2.x 的 BasicTransform.__init__ 只接受 p，
        # always_apply 已改为属性；传进去会被静默丢弃，故在此自行折算。
        super().__init__(p=1.0 if always_apply else p)
        lo, hi = (int(round(v)) for v in scale)
        # 强度缩放（scale_ancient_cfg）会把整数幅度键向下取整：
        # morph_scale=3 × α=0.25 → 0，scale=(1, 0) 会让
        # rng.integers(low, high+1) 抛 "low >= high"（2026-10-26 GPU 实测踩坑）。
        # 上限钳到下限，既保住算子可用，又等价于"最小强度"语义。
        hi = max(hi, lo)
        self.scale = (lo, hi)

    def apply(self, img, **params):
        low, high = self.scale
        rng = getattr(self, "random_generator", None)
        if rng is not None:                      # albumentations >= 1.4.21
            op = "dilation" if rng.random() < 0.5 else "erosion"
            k = int(rng.integers(low, high + 1))
        else:                                    # 旧版本
            import random as _random
            op = _random.choice(("dilation", "erosion"))
            k = _random.randint(low, high)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        if op == "dilation":
            return cv2.dilate(img, kernel, iterations=1)
        return cv2.erode(img, kernel, iterations=1)

    def get_transform_init_args_names(self):
        return ("scale",)


class StrokeAwareAugment(A.ImageOnlyTransform):
    """
    笔画区域感知局部增强（B7）—— OracleGCD (ICDAR 2025) 双粒度增强的**细粒度分支**。

    OracleGCD 的做法是：先用**自适应阈值分割**定位显著笔画区域，再对这些区域施加
    针对性的局部变换，而不是对整图均匀施加同一强度。其动机是古文字（甲骨文/金文）的
    判别信息高度集中在少数笔画与部件上：
      * 整图均匀轻形变  → 笔画区域实际没被动到，学不到不变性；
      * 整图均匀强形变  → 笔画被折断、部件拓扑被破坏，标签反而变脏。
    因此"按笔画区域定位后再局部扰动"比"整图同强度扰动"更契合本任务。

    本算子每次 apply 的流程：
      1. 灰度化 → **Otsu 自适应阈值** → 得到墨迹掩膜（白底黑字，故用 THRESH_BINARY_INV）
      2. 连通域分析，按面积过滤掉石花噪点与整版墨块，得到"显著笔画区域"候选
      3. 按面积加权随机抽 1~max_regions 个区域的包围盒，对盒内做三选一局部变换：
           - 局部弹性形变（笔画走向微扰，最贴近刻写 / 拓印差异）
           - 局部形态学（该区域单独加粗 / 变细，模拟局部刻痕深浅）
           - 局部残损（盒内随机小矩形填白，模拟局部石花剥蚀）
      4. 原位写回。墨迹占比异常（近似空白或近似全黑）、无有效连通域时直接跳过。

    不对称性（asymmetric）：整图分支（上面的 ElasticTransform / GridDistortion 等）
    作用于全图，本算子只作用于被抽中的笔画区域——作用域与强度都不同，
    等价于 OracleGCD 的 coarse / fine 双视图，这里以概率 p 在同一张图上触发。

    必须在 uint8 域、Normalize 之前使用。
    """

    def __init__(self, max_regions: int = 2,
                 min_area_ratio: float = 0.004, max_area_ratio: float = 0.35,
                 warp_alpha=(2.0, 6.0), warp_sigma=(3.0, 6.0),
                 morph_scale=(1, 2), dropout_max_ratio: float = 0.25,
                 pad: int = 2, always_apply: bool = False, p: float = 0.5):
        # 同上：2.x 不接受 always_apply 构造参数
        super().__init__(p=1.0 if always_apply else p)
        self.max_regions = int(max_regions)
        self.min_area_ratio = float(min_area_ratio)
        self.max_area_ratio = float(max_area_ratio)
        self.warp_alpha = tuple(float(v) for v in warp_alpha)
        self.warp_sigma = tuple(float(v) for v in warp_sigma)
        self.morph_scale = tuple(int(v) for v in morph_scale)
        self.dropout_max_ratio = float(dropout_max_ratio)
        self.pad = int(pad)

    # ---------- 随机源（兼容 albumentations 新旧版本） ----------
    @property
    def _rng(self):
        return getattr(self, "random_generator", None)

    def _rand(self):
        rng = self._rng
        return float(rng.random()) if rng is not None else float(np.random.random())

    def _uniform(self, a, b):
        rng = self._rng
        return float(rng.uniform(a, b)) if rng is not None else float(np.random.uniform(a, b))

    def _randint(self, a, b):
        """闭区间 [a, b]。"""
        rng = self._rng
        return int(rng.integers(a, b + 1)) if rng is not None else int(np.random.randint(a, b + 1))

    # ---------- 三种局部算子 ----------
    @staticmethod
    def _local_warp(patch: np.ndarray, alpha: float, sigma: float) -> np.ndarray:
        """局部弹性形变：随机低分辨率位移场 → 上采样 → 高斯平滑 → remap。"""
        h, w = patch.shape[:2]
        if min(h, w) < 4:
            return patch
        gh = gw = 4
        rng_field = np.random.default_rng()
        dx = rng_field.normal(0.0, alpha, (gh, gw)).astype(np.float32)
        dy = rng_field.normal(0.0, alpha, (gh, gw)).astype(np.float32)
        dx = cv2.GaussianBlur(cv2.resize(dx, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), sigma)
        dy = cv2.GaussianBlur(cv2.resize(dy, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), sigma)
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return cv2.remap(patch, xs + dx, ys + dy,
                         interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _local_morph(patch: np.ndarray, k: int, thicken: bool) -> np.ndarray:
        """局部形态学。白底黑字：erode 让黑笔画变粗，dilate 让黑笔画变细。"""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        return cv2.erode(patch, kernel, iterations=1) if thicken else cv2.dilate(patch, kernel, iterations=1)

    @staticmethod
    def _local_dropout(patch: np.ndarray, max_ratio: float) -> np.ndarray:
        """局部残损：盒内随机一个小矩形填白（模拟石花 / 剥蚀）。绝不能填 0。"""
        h, w = patch.shape[:2]
        rh = max(1, int(round(h * max_ratio * np.random.uniform(0.4, 1.0))))
        rw = max(1, int(round(w * max_ratio * np.random.uniform(0.4, 1.0))))
        y0 = np.random.randint(0, max(1, h - rh + 1))
        x0 = np.random.randint(0, max(1, w - rw + 1))
        out = patch.copy()
        out[y0:y0 + rh, x0:x0 + rw] = WHITE
        return out

    # ---------- 主流程 ----------
    def apply(self, img, **params):
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        if gray.dtype != np.uint8:
            gray = gray.astype(np.uint8)

        # 1) Otsu 自适应阈值 → 墨迹掩膜
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ink_ratio = float((ink > 0).mean())
        if not (self.min_area_ratio <= ink_ratio <= 0.90):
            return img                      # 近似空白 / 近似全黑，分割不可靠

        # 2) 连通域分析，按面积过滤
        n, _labels, stats, _cent = cv2.connectedComponentsWithStats(ink, connectivity=8)
        if n <= 1:
            return img
        total = float(h * w)
        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
        lo, hi = self.min_area_ratio * total, self.max_area_ratio * total
        keep = np.where((areas >= lo) & (areas <= hi))[0]
        if keep.size == 0:
            return img

        # 3) 面积加权不放回抽样：大部件更可能被选中，但小笔画也有机会
        k = min(self.max_regions, keep.size)
        probs = areas[keep] / areas[keep].sum()
        probs = probs / probs.sum()
        rng = self._rng
        if rng is not None:
            picked = rng.choice(keep.size, size=k, replace=False, p=probs)
        else:
            picked = np.random.choice(keep.size, size=k, replace=False, p=probs)

        out = img.copy()
        op_names = ["warp", "morph"] + (["drop"] if self.dropout_max_ratio > 0 else [])
        for idx in np.atleast_1d(picked):
            i = int(keep[int(idx)]) + 1      # +1：跳过背景标签 0
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            x0, y0 = max(0, x - self.pad), max(0, y - self.pad)
            x1, y1 = min(w, x + bw + self.pad), min(h, y + bh + self.pad)
            patch = out[y0:y1, x0:x1]
            if patch.size == 0:
                continue

            op = op_names[self._randint(0, len(op_names) - 1)]
            if op == "warp":
                patch = self._local_warp(patch, self._uniform(*self.warp_alpha),
                                         self._uniform(*self.warp_sigma))
            elif op == "morph":
                patch = self._local_morph(patch, self._randint(*self.morph_scale),
                                          self._rand() < 0.5)
            else:
                patch = self._local_dropout(patch, self.dropout_max_ratio)
            out[y0:y1, x0:x1] = patch
        return out

    def get_transform_init_args_names(self):
        return ("max_regions", "min_area_ratio", "max_area_ratio", "warp_alpha",
                "warp_sigma", "morph_scale", "dropout_max_ratio", "pad")


def build_ancient_transform(image_size: int = 224, cfg: dict = None,
                            gray_norm: bool = False,
                            resize_mode: str = "resize"):
    """
    构造古文字训练增强流水线。

    Args:
        image_size:  目标边长
        cfg:         config['augmentation']['ancient'] 字典，缺省键用 DEFAULTS
        gray_norm:   是否用三通道相同的 mean/std 归一化（需与 maxvit_v2 的 gray_stem 配套）
        resize_mode: "resize"（等比拉伸，与现有 dataset 一致）| "pad_crop"（保持长宽比后白底裁切）

    Returns:
        albumentations.Compose
    """
    cfg = cfg or {}
    mean = [_GRAY_MEAN] * 3 if gray_norm else IMAGENET_MEAN
    std = [_GRAY_STD] * 3 if gray_norm else IMAGENET_STD

    if not cfg.get("enabled", True):
        # 退化成与 data/dataset.py::get_transform(train=True) 完全一致的行为
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])

    d = dict(DEFAULTS)
    d.update({k: v for k, v in cfg.items() if k != "enabled"})

    ops = []

    # ---------- 尺寸 ----------
    if resize_mode == "pad_crop":
        canvas = int(round(image_size * 1.15))
        ops.append(A.LongestMaxSize(max_size=canvas))
        # 2.x 用 fill、1.x 用 value。写错不会报错，只会静默退回默认黑填充 ——
        # 在 pad_crop 模式下这会在字形四周镶一圈黑边，等于凭空造笔画。
        _pad = _add_any_return(
            "PadIfNeeded",
            dict(min_height=canvas, min_width=canvas,
                 border_mode=cv2.BORDER_CONSTANT, fill=_WHITE_FILL, p=1.0),
            dict(min_height=canvas, min_width=canvas,
                 border_mode=cv2.BORDER_CONSTANT, value=WHITE, p=1.0),
            critical=True)
        if _pad is not None:
            ops.append(_pad)
        ops.append(A.RandomCrop(height=image_size, width=image_size, p=1.0))
    else:
        ops.append(A.Resize(image_size, image_size))

    # ---------- 1. 整体几何（保结构，禁翻转） ----------
    # 所有这些算子都会产生边界填充，白底黑字图必须确保 fill=_WHITE_FILL，
    # 否则旋转/透视出来的黑边会被当成笔画 —— 故 critical=True。
    _geo = dict(
        scale=(1.0 - d["scale_limit"], 1.0 + d["scale_limit"]),
        translate_percent=d["translate_percent"],
        rotate=(-d["rotate_limit"], d["rotate_limit"]),
        shear=(-d["shear_limit"], d["shear_limit"]),
        p=d["affine_prob"],
    )
    _add_any(ops, "Affine",
             # albumentations >= 2.0
             dict(_geo, border_mode=cv2.BORDER_CONSTANT, fill=_WHITE_FILL),
             # albumentations 1.x
             dict(_geo, mode=cv2.BORDER_CONSTANT, cval=WHITE),
             critical=True)

    if d["perspective_prob"] > 0:
        _add_any(ops, "Perspective",
                 dict(scale=(0.02, d["perspective_scale"]), fill=_WHITE_FILL,
                      p=d["perspective_prob"]),                      # >=2.0
                 dict(scale=(0.02, d["perspective_scale"]), pad_val=WHITE,
                      p=d["perspective_prob"]),                      # 1.x
                 critical=True)

    # ---------- 2. 非刚性形变（刻写 / 拓印形变） ----------
    if d["elastic_prob"] > 0:
        _add_any(ops, "ElasticTransform",
                 # >=2.0：alpha_affine 已被移除
                 dict(alpha=d["elastic_alpha"], sigma=d["elastic_sigma"],
                      border_mode=cv2.BORDER_CONSTANT, fill=_WHITE_FILL,
                      p=d["elastic_prob"]),
                 dict(alpha=d["elastic_alpha"], sigma=d["elastic_sigma"],
                      alpha_affine=d["elastic_alpha_affine"], value=WHITE,
                      p=d["elastic_prob"]),
                 critical=True)
    if d["grid_distort_prob"] > 0:
        _add_any(ops, "GridDistortion",
                 dict(num_steps=d["grid_num_steps"],
                      distort_limit=d["grid_distort_limit"],
                      border_mode=cv2.BORDER_CONSTANT, fill=_WHITE_FILL,
                      p=d["grid_distort_prob"]),
                 dict(num_steps=d["grid_num_steps"],
                      distort_limit=d["grid_distort_limit"], value=WHITE,
                      p=d["grid_distort_prob"]),
                 critical=True)
    if d["optical_distort_prob"] > 0:
        _add_any(ops, "OpticalDistortion",
                 # >=2.0：shift_limit 已被移除
                 dict(distort_limit=d["optical_distort_limit"],
                      border_mode=cv2.BORDER_CONSTANT, fill=_WHITE_FILL,
                      p=d["optical_distort_prob"]),
                 dict(distort_limit=d["optical_distort_limit"],
                      shift_limit=d["optical_shift_limit"], value=WHITE,
                      p=d["optical_distort_prob"]),
                 critical=True)

    # ---------- 3. 笔画粗细（形态学） ----------
    if d["morph_prob"] > 0:
        ops.append(RandomMorphology(scale=(1, d["morph_scale"]), p=d["morph_prob"]))

    # ---------- 3.5 笔画区域感知局部增强（B7，OracleGCD 细粒度分支） ----------
    if d["stroke_aware_prob"] > 0:
        alpha_hi = float(d["stroke_aware_warp_alpha"])
        sigma_mid = float(d["stroke_aware_warp_sigma"])
        ops.append(StrokeAwareAugment(
            max_regions=d["stroke_aware_max_regions"],
            min_area_ratio=d["stroke_aware_min_area_ratio"],
            max_area_ratio=d["stroke_aware_max_area_ratio"],
            warp_alpha=(0.4 * alpha_hi, alpha_hi),
            warp_sigma=(0.6 * sigma_mid, 1.4 * sigma_mid),
            morph_scale=(1, d["stroke_aware_morph_scale"]),
            dropout_max_ratio=d["stroke_aware_dropout_max_ratio"],
            p=d["stroke_aware_prob"],
        ))

    # ---------- 4. 残损 / 遮挡（拓片破损、石花） ----------
    if d["coarse_dropout_prob"] > 0:
        _sz = int(d["coarse_dropout_max_size"])
        _add_any(ops, "CoarseDropout",
                 # >=2.0：孔数改为区间、孔尺寸改为 (像素或比例) 区间
                 dict(num_holes_range=(1, int(d["coarse_dropout_max_holes"])),
                      hole_height_range=(max(2, _sz // 3), _sz),
                      hole_width_range=(max(2, _sz // 3), _sz),
                      fill=_WHITE_FILL, p=d["coarse_dropout_prob"]),
                 dict(max_holes=d["coarse_dropout_max_holes"],
                      max_height=_sz, max_width=_sz, min_holes=1,
                      fill_value=WHITE, p=d["coarse_dropout_prob"]),
                 dict(max_holes=d["coarse_dropout_max_holes"],
                      max_height=_sz, max_width=_sz, min_holes=1,
                      fill=_WHITE_FILL, p=d["coarse_dropout_prob"]),
                 critical=True)
    if d["gridmask_prob"] > 0:
        _add(ops, "GridMask", ratio=d["gridmask_ratio"],
             rotate=d["gridmask_rotate"], fill=_WHITE_FILL, p=d["gridmask_prob"])

    # ---------- 5. 成像质量（拓片清晰度 / 墨渗 / 风化） ----------
    if d["blur_prob"] > 0:
        ops.append(A.OneOf([
            A.Blur(blur_limit=(3, d["blur_limit"]), p=1.0),
            A.MotionBlur(blur_limit=(3, d["blur_limit"]), p=1.0),
            A.GaussianBlur(blur_limit=(3, d["blur_limit"]), p=1.0),
        ], p=d["blur_prob"]))
    if d["sharpen_prob"] > 0:
        _add(ops, "Sharpen", alpha=(0.1, d["sharpen_alpha"]),
             lightness=(0.9, 1.1), p=d["sharpen_prob"])
    if d["noise_prob"] > 0:
        # albumentations>=2.0 用 std_range；1.4.x 用 var_limit
        gauss = _make("GaussNoise", std_range=(d["noise_std_min"], d["noise_std_max"]), p=1.0)
        if gauss is None:
            gauss = _make("GaussNoise", var_limit=(5.0, 25.0), p=1.0)
        mult = _make("MultiplicativeNoise", multiplier=(0.9, 1.1), per_channel=False, p=1.0)
        cands = [t for t in (gauss, mult) if t is not None]
        if len(cands) == 1:
            cands[0].p = d["noise_prob"]      # 只有一个候选时直接按概率施加
            ops.append(cands[0])
        elif cands:
            ops.append(A.OneOf(cands, p=d["noise_prob"]))
    if d["downscale_prob"] > 0:
        _add_any(ops, "Downscale",
                 # >=2.0：scale_min/max → scale_range，interpolation → interpolation_pair
                 dict(scale_range=(d["downscale_min"], d["downscale_max"]),
                      interpolation_pair={"downscale": cv2.INTER_LINEAR,
                                          "upscale": cv2.INTER_LINEAR},
                      p=d["downscale_prob"]),
                 dict(scale_min=d["downscale_min"], scale_max=d["downscale_max"],
                      interpolation=cv2.INTER_LINEAR, p=d["downscale_prob"]))

    # ---------- 6. 极轻微的灰度扰动（二值图上作用有限，保持小幅） ----------
    if d["brightness_contrast_prob"] > 0:
        ops.append(A.RandomBrightnessContrast(
            brightness_limit=d["brightness_limit"],
            contrast_limit=d["contrast_limit"],
            p=d["brightness_contrast_prob"],
        ))

    ops.append(A.Normalize(mean=mean, std=std))
    ops.append(ToTensorV2())
    return A.Compose(ops)


def build_val_transform(image_size: int = 224, gray_norm: bool = False,
                        resize_mode: str = "resize"):
    """验证 / 测试集变换：只做尺寸与归一化，与 data/dataset.py 的 val 分支保持一致。"""
    mean = [_GRAY_MEAN] * 3 if gray_norm else IMAGENET_MEAN
    std = [_GRAY_STD] * 3 if gray_norm else IMAGENET_STD
    if resize_mode == "pad_crop":
        canvas = int(round(image_size * 1.15))
        return A.Compose([
            A.LongestMaxSize(max_size=canvas),
            _add_any_return(
                "PadIfNeeded",
                dict(min_height=canvas, min_width=canvas,
                     border_mode=cv2.BORDER_CONSTANT, fill=_WHITE_FILL, p=1.0),
                dict(min_height=canvas, min_width=canvas,
                     border_mode=cv2.BORDER_CONSTANT, value=WHITE, p=1.0),
                critical=True),
            A.CenterCrop(height=image_size, width=image_size, p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])


# 可随强度系数缩放的几何 / 形变幅度键（论文 §5.1「增广强度消融」用）
_STRENGTH_KEYS = (
    # 保结构仿射
    "rotate_limit", "shear_limit", "scale_limit", "translate_percent",
    "perspective_scale",
    # 非刚性形变
    "elastic_alpha", "elastic_sigma", "elastic_alpha_affine",
    "grid_distort_limit", "optical_distort_limit", "optical_shift_limit",
    # 笔画形态
    "morph_scale", "stroke_scale",
)


def scale_ancient_cfg(cfg, alpha: float = 1.0):
    """
    把增强配置里的**幅度类**参数整体乘以 alpha（概率类参数不动）。

    存在理由：论文 §5.1 提出「双增广的两次增强必须足够独立且足够强 —— 太弱则
    正样本对退化为近恒等复制，太强则破坏判别性拓扑」，并承诺给出强度扫描的
    消融。要跑这条消融，就必须有一个**只改幅度、不改算子组合**的旋钮；
    手动改 config.yaml 既容易改漏，也无法在同一份结果 JSON 里留痕。

    概率类参数（*_prob）刻意不缩放：否则 alpha 同时改变了"触发率"和"幅度"，
    消融就不是单变量了。

    Args:
        cfg:   config['augmentation']['ancient'] 那样的 dict（不会原地修改）
        alpha: 强度系数，1.0 = 原配置

    Returns:
        (new_cfg, applied) —— new_cfg 为新 dict，applied 为实际被缩放的键名列表
    """
    if cfg is None:
        return None, []
    alpha = float(alpha)
    out = dict(cfg)
    applied = []
    if abs(alpha - 1.0) < 1e-12:
        return out, applied
    if alpha <= 0:
        raise ValueError(f"--aug-alpha 必须 > 0，收到 {alpha!r}")
    for k in _STRENGTH_KEYS:
        v = out.get(k, None)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = type(v)(v * alpha) if isinstance(v, int) else v * alpha
            applied.append(k)
    return out, applied


def verify_white_fill(transform, image_size: int = 224,
                      n_trials: int = 8, tol: int = 8) -> bool:
    """
    【哨兵自检】用一张**纯白图**跑 n_trials 次增强流水线，检查是否被注入了黑边/黑块。

    存在意义：白底黑字图上，任何错误的边界填充（黑边）都会被网络当成真实笔画。
    这类 bug 不会让训练崩，只会让精度悄悄掉一两个点，靠肉眼看 loss 永远发现不了。
    而且它高度依赖 albumentations / OpenCV 版本（见 _WHITE_FILL 的注释），
    换环境就会复发 —— 所以必须做成可自动执行的断言，而不是写在文档里的注意事项。

    Args:
        transform: 增强流水线（albumentations Compose 或任何可 __call__ 的对象）
        image_size: 测试图边长
        n_trials:   重复次数（多数算子是概率触发，单次可能碰不到）
        tol:        允许的最小像素偏离 255 的容差（插值振铃 / 归一化往返误差）

    Returns:
        True 表示未检出黑填充污染。
    """
    white = np.full((image_size, image_size, 3), 255, np.uint8)
    worst = 255
    for _ in range(n_trials):
        out = transform(image=white)
        arr = out["image"]
        arr = arr.detach().cpu().numpy() if hasattr(arr, "detach") else np.asarray(arr)
        if arr.ndim == 3 and arr.shape[0] == 3:              # (C,H,W) tensor
            arr = arr.transpose(1, 2, 0)
        if arr.dtype != np.uint8:                            # 已归一化，折算回 0-255
            arr = np.clip(arr * 255.0, 0, 255)
        worst = min(worst, int(arr.min()))
    ok = worst >= 255 - tol
    if not ok:
        logger.error(
            f"❌ 增强流水线在纯白图上产生了暗像素（min={worst}），疑似黑填充污染。"
            f"请检查 albumentations 版本与 fill 参数（当前 {_ALB_VER}）。"
        )
    return ok


# ------------------------------------------------------------
# 默认值（保守起步；想更激进可调 config.yaml 的 augmentation.ancient）
# ------------------------------------------------------------
DEFAULTS = {
    # 整体仿射
    "rotate_limit": 8,          # 古文字有方向性，不要超过 ~10°
    "shear_limit": 6,
    "scale_limit": 0.12,
    "translate_percent": 0.03,
    "affine_prob": 0.6,

    # 透视
    "perspective_prob": 0.15,
    "perspective_scale": 0.06,

    # 非刚性形变
    "elastic_prob": 0.30,
    "elastic_alpha": 40,
    "elastic_sigma": 6,
    "elastic_alpha_affine": 12,

    "grid_distort_prob": 0.25,
    "grid_num_steps": 5,
    "grid_distort_limit": 0.15,

    "optical_distort_prob": 0.10,
    "optical_distort_limit": 0.08,
    "optical_shift_limit": 0.03,

    # 笔画粗细（形态学）
    "morph_prob": 0.30,
    "morph_scale": 3,

    # B7 笔画区域感知局部增强（OracleGCD, ICDAR 2025 的细粒度分支）
    # 对 Otsu 分割出的显著笔画连通域做局部弹性形变 / 局部粗细 / 局部残损
    "stroke_aware_prob": 0.35,
    "stroke_aware_max_regions": 2,
    "stroke_aware_min_area_ratio": 0.004,   # 过滤石花噪点
    "stroke_aware_max_area_ratio": 0.35,    # 过滤整版墨块
    "stroke_aware_warp_alpha": 5.0,         # 局部形变位移标准差（像素）
    "stroke_aware_warp_sigma": 4.0,         # 位移场平滑尺度
    "stroke_aware_morph_scale": 2,
    "stroke_aware_dropout_max_ratio": 0.25,

    # 残损 / 遮挡
    "coarse_dropout_prob": 0.25,
    "coarse_dropout_max_holes": 4,
    "coarse_dropout_max_size": 24,
    "gridmask_prob": 0.0,       # 需要 albumentations>=1.4.14，默认关闭
    "gridmask_ratio": 0.5,
    "gridmask_rotate": 15,

    # 成像质量
    "blur_prob": 0.20,
    "blur_limit": 5,
    "sharpen_prob": 0.15,
    "sharpen_alpha": 0.5,
    "noise_prob": 0.20,
    "noise_std_min": 0.01,
    "noise_std_max": 0.06,
    "downscale_prob": 0.10,
    "downscale_min": 0.5,
    "downscale_max": 0.9,

    # 灰度扰动（二值图上作用有限，保持很小）
    "brightness_contrast_prob": 0.20,
    "brightness_limit": 0.08,
    "contrast_limit": 0.08,
}
