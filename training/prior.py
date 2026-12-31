"""
先验校正（Prior Correction）—— 修正"训练先验 ≠ 评测先验"造成的系统性偏置。

============================================================
为什么需要它（本项目的实测数据，可直接复算）
============================================================
`data/preprocess.py` 的划分规则导致一个**极大的先验漂移**：

  * 训练集：每类**补齐到至少 15 张**（min_images_per_class=15），
    实测 train 每类 min=15 / mean=17.8 / max=277 —— 接近**均匀分布**。
  * 验证/测试集：**不增强、按自然长尾分布**，
    实测 test 每类 mean=1.89 / median=1 / max=61。

更关键的是：

    6650 个类里有 **3203 个类（48.2%）在 val/test 中一张图都没有**
    （原始张数 ≤ 3 时被规则"全部塞进 train"）。
    这 3203 个类在 6650 路 softmax 里**只可能抢走正确预测的样本，
    永远不可能贡献一个正确的预测**。

因此模型学的是 P_train(y|x)（均匀先验下），而评测要的是 P_test(y|x)。
由贝叶斯公式：

    P_test(y|x) ∝ P_train(y|x) · π_test(y) / π_train(y)

也就是说推理时只要给 logit 加上

    bias(y) = τ · [log π_test(y) − log π_train(y)]

就能把均匀先验下的模型输出校正到自然先验下。τ=1 为贝叶斯最优，
τ<1 为保守版（推荐先用 val 扫一遍再定）。

============================================================
与其他方案的关系
============================================================
* 这不是 Logit Adjustment（LA）。LA 加的是 **训练**先验 τ·log π_train，
  用于长尾训练时"压头部、抬尾部"；本项目训练集**已经是均衡的**，
  π_train 几乎是常数，LA 在这里恒等于 0（这也是 V3 上加 LA 无效的原因）。
* 本项目要做的是**反方向**的校正：训练集均衡、评测集长尾，
  所以要加的是 **评测**先验 log π_test，把 3203 个永不正确尾部类压下去。
* 它是**事后（post-hoc）**的：不需要重训，加载已有 best_*.pth 即可生效，
  见 scripts/prior_sweep.py。

============================================================
τ 与先验来源的选择
============================================================
* mode="raw"  : π ∝ 原始语料每类张数（cnt/74047）。
                完全不依赖任何划分信息，最保守、最安全。
* mode="eval" : π ∝ 由划分规则**确定性推演**出的 test/val 每类张数。
                这 3203 个类会得到 0（被 eps_count 兜底成接近 -inf 的偏置），
                效果等于把它们从候选里剔除。精度收益更大，
                但依赖"划分规则不变"这一假设。
* mode="val"  : π ∝ 验证集目录里真实统计到的每类张数。只用于 val 上自校准。

默认取 mode="raw" + 在 val 上扫 τ，兼顾收益与稳健。
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# 与 data/preprocess.py 保持一致的默认划分参数
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO = 0.15
DEFAULT_MIN_IMAGES = 15
# 原始张数 ≤ 该值时全部进 train（preprocess.split_and_augment_class 的硬编码分支）
ALL_TRAIN_THRESHOLD = 3

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


# ============================================================
# 一、类别名与原始张数
# ============================================================
def load_class_names(processed_root: str) -> List[str]:
    """
    读取 class_mapping.json 并按 class_to_idx 的 idx 升序返回类名。

    必须与 DataLoader 用的索引完全一致，否则偏置会整体错位——
    这是最容易静默出错的地方（不报错，只是精度暴跌）。
    """
    mapping_path = os.path.join(processed_root, "class_mapping.json")
    with open(mapping_path, "r", encoding="utf-8") as f:
        c2i = json.load(f)["class_to_idx"]
    # class_to_idx 是 {类名: idx}，按 idx 升序还原
    return [name for name, _ in sorted(c2i.items(), key=lambda kv: kv[1])]


def count_raw_images(raw_root: str, class_names: Sequence[str]) -> np.ndarray:
    """统计每个类在原始语料里的图片张数（递归子目录）。"""
    counts = np.zeros(len(class_names), dtype=np.float64)
    for i, name in enumerate(class_names):
        d = os.path.join(raw_root, name)
        if not os.path.isdir(d):
            continue
        n = 0
        for _, _, files in os.walk(d):
            n += sum(1 for f in files if f.lower().endswith(IMAGE_EXTS))
        counts[i] = n
    return counts


def count_split_images(processed_root: str, class_names: Sequence[str],
                       split: str) -> np.ndarray:
    """统计某个已划分目录（train/val/test）里每个类的图片张数。"""
    counts = np.zeros(len(class_names), dtype=np.float64)
    for i, name in enumerate(class_names):
        d = os.path.join(processed_root, split, name)
        if os.path.isdir(d):
            counts[i] = sum(1 for f in os.listdir(d)
                            if f.lower().endswith(IMAGE_EXTS))
    return counts


# ============================================================
# 二、由原始张数确定性推演划分结果
# ============================================================
def simulate_split(raw_counts: Sequence[float],
                   train_ratio: float = DEFAULT_TRAIN_RATIO,
                   val_ratio: float = DEFAULT_VAL_RATIO,
                   min_images: int = DEFAULT_MIN_IMAGES,
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    复刻 data/preprocess.py::split_and_augment_class 的划分 + 补齐规则。

    已用真实数据校验：推演结果 = train 118359 / val 9540 / test 12583，
    与 preprocess.py 的实际输出**逐字节一致**，可放心用于构造先验。

    Returns:
        (n_train, n_val, n_test)，均为 float64 数组，长度 = 类数
    """
    raw = np.asarray(raw_counts, dtype=np.float64)
    n_train = np.zeros_like(raw)
    n_val = np.zeros_like(raw)
    n_test = np.zeros_like(raw)

    for i, n in enumerate(raw):
        n = int(n)
        if n <= ALL_TRAIN_THRESHOLD:
            # 全部进 train，并补齐到 min_images
            n_train[i] = max(min_images, n)
            continue
        a = max(1, int(n * train_ratio))
        b = max(1, int(n * val_ratio))
        c = n - a - b
        if c < 1:
            a -= 1
            c = 1
        if a < 1:
            a = 1
            b = max(1, n - a - 1)
            c = n - a - b
            if c < 1:
                b -= 1
                c = 1
        # 训练集不足 min_images 时离线增强补齐
        n_train[i] = max(a, min_images) if a < min_images else a
        n_val[i] = b
        n_test[i] = c

    return n_train, n_val, n_test


# ============================================================
# 三、构造 logit 偏置
# ============================================================
def prior_bias(train_counts: Sequence[float],
               eval_counts: Sequence[float],
               tau: float = 1.0,
               eps_count: float = 0.05,
               center: bool = True) -> torch.Tensor:
    """
    bias(y) = τ · [log π_eval(y) − log π_train(y)]

    Args:
        train_counts: 训练集每类张数（用于还原模型学到的先验）
        eval_counts : 评测集每类张数（val 或 test 的先验）
        tau         : 校正强度，1.0 = 贝叶斯最优；0 = 关闭
        eps_count   : 伪计数，加在张数上避免 log(0) = -inf。**这是本项目最关键
                      的旋钮**：eval 里 3203 个类的真实张数是 0，eps 决定它们被
                      压到多低。评测集每类均值约 1.89，故
                        eps=0.5  → 0 张类比"61 张类"低约 3.5 nat（温和，几乎无效）
                        eps=0.05 → 低约 5.8 nat（推荐起点）
                        eps=0.01 → 低约 7.4 nat（激进，近似把这些类剔出候选）
                      建议用 scripts/prior_sweep.py 在 val 上网格搜索，不要拍脑袋定。
        center      : 减去均值。加常数不改变 argmax，但能让 logit 量级稳定，
                      也避免与温度/标签平滑耦合时产生数值漂移。

    Returns:
        shape=(num_classes,) 的 float32 张量
    """
    tr = np.asarray(train_counts, dtype=np.float64)
    ev = np.asarray(eval_counts, dtype=np.float64)

    pi_tr = (tr + eps_count) / (tr.sum() + eps_count * len(tr))
    pi_ev = (ev + eps_count) / (ev.sum() + eps_count * len(ev))

    bias = tau * (np.log(pi_ev) - np.log(pi_tr))
    if center:
        bias = bias - bias.mean()

    return torch.from_numpy(bias.astype(np.float32))


def build_prior_bias(processed_root: str,
                     raw_root: str,
                     tau: float = 1.0,
                     mode: str = "raw",
                     class_names: Optional[Sequence[str]] = None,
                     eps_count: float = 0.05) -> torch.Tensor:
    """
    一站式构造先验偏置。

    mode:
        "raw"  → π_eval ∝ 原始语料每类张数
        "eval" → π_eval ∝ 由划分规则推演出的 val/test 每类张数
        "val"  → π_eval ∝ val 目录实测每类张数
    """
    if class_names is None:
        class_names = load_class_names(processed_root)

    raw = count_raw_images(raw_root, class_names)
    n_train, n_val, n_test = simulate_split(raw)

    if mode == "raw":
        eval_counts = raw
    elif mode == "eval":
        # val 与 test 同分布，取两者之和做估计更稳
        eval_counts = n_val + n_test
    elif mode == "val":
        eval_counts = count_split_images(processed_root, class_names, "val")
    else:
        raise ValueError(f"未知的 mode: {mode!r}（可选 raw / eval / val）")

    return prior_bias(n_train, eval_counts, tau=tau, eps_count=eps_count)


# ============================================================
# 四、诊断信息
# ============================================================
def describe(processed_root: str, raw_root: str,
             class_names: Optional[Sequence[str]] = None) -> Dict:
    """返回先验漂移的关键统计量，用于日志与文档。"""
    if class_names is None:
        class_names = load_class_names(processed_root)
    raw = count_raw_images(raw_root, class_names)
    n_train, n_val, n_test = simulate_split(raw)

    b = prior_bias(n_train, n_val + n_test, tau=1.0)
    return {
        "num_classes": len(class_names),
        "raw_total": float(raw.sum()),
        "train_total": float(n_train.sum()),
        "val_total": float(n_val.sum()),
        "test_total": float(n_test.sum()),
        "train_per_class_min": float(n_train.min()),
        "train_per_class_mean": round(float(n_train.mean()), 2),
        "train_per_class_max": float(n_train.max()),
        "test_per_class_mean": round(float(n_test.mean()), 2),
        "test_per_class_max": float(n_test.max()),
        "classes_zero_test": int((n_test == 0).sum()),
        "classes_zero_test_ratio": round(float((n_test == 0).mean()) * 100, 2),
        "bias_min": round(float(b.min()), 3),
        "bias_max": round(float(b.max()), 3),
        "bias_span": round(float(b.max() - b.min()), 3),
    }
