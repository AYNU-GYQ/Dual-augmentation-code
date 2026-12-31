"""
training/void_class.py
======================
「仅训练类（void class）」问题的三种解法共用工具库。

背景（实测数据）
----------------
    train : 6650 类 / 118,359 张
    val   : 3447 类 /   9,539 张
    test  : 3447 类 /  12,583 张

    有 **3,203 个类（48.2%）在验证/测试集中一张样本都没有**，却占用了
    **48,045 张训练图（40.6%）**。这些类称为 **仅训练类 / void class**；
    其余 3,447 个在验证或测试里出现过的类称为 **可评测类 / evaluable class**。

⚠️ 口径（重要）
--------------
本模块**从不删除任何类别或训练图片**。全部三种方案都保留 6650 类与全部 118,359 张
训练图；区别只在于"分类头的输出空间"和"损失怎么算"：

    方案 1  训练期 6650 类全参与；推理期把不可评测类的 logits 置为 -inf
            → 同一个 checkpoint，评测准确率单调不降（见 EVAL_MASK_MONOTONE 说明）。
    方案 2  方案 1 + 训练期给 void 类更小的 CE 权重（默认 0.3，可评测类 = 1.0）
            → 减少表征容量被不可评测字形挤占。
    方案 3  分类头缩到 3447 类并与 val/test 对齐（彻底消除 48% 死权重行）；
            void 类的 48,045 张图不再参与 CE，而是作为 SupCon 的**对比学习负样本**，
            把 3447 类的特征边界拉开。

三种方案的 labels 口径
----------------------
    方案 1/2  沿用 class_mapping.json 的原始顺序（0..6649），不做任何重排。
              评测掩码是一个长度 6650 的 bool 向量。
    方案 3    需要"可评测类排在前面"，因此**重排**标签索引：
              可评测类占 [0, n_eval)，void 类占 [n_eval, n_eval+n_void)。
              重排不是删类 —— 训练样本数不变，只是 void 类不再占用分类头输出行，
              SupCon 仍用重排后的完整标签（0..6649）做同/异类分组。
"""
import os
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ============================================================
# 1. 类别划分
# ============================================================
def load_full_mapping(processed_root):
    """读 class_mapping.json 的完整 6650 类映射。"""
    mapping_path = os.path.join(processed_root, "class_mapping.json")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"缺少 {mapping_path}，请先跑 data/preprocess.py")
    with open(mapping_path, "r", encoding="utf-8") as f:
        return json.load(f)["class_to_idx"]


def _split_class_names(processed_root, split):
    p = os.path.join(processed_root, split)
    if not os.path.isdir(p):
        raise FileNotFoundError(f"找不到划分目录: {p}")
    return {d for d in os.listdir(p) if os.path.isdir(os.path.join(p, d))}


def split_eval_void(processed_root, full_map):
    """
    返回 (eval_names, void_names)。

    eval = val|test 中至少出现过一次的类别；void = 其余类别。
    交集为空、并集 = full_map 的键（顺序被打乱，需要时用 sorted）。
    """
    evaluable = _split_class_names(processed_root, "val") | \
                _split_class_names(processed_root, "test")
    evaluable &= set(full_map)          # 防御：目录里有但映射里没有的类
    eval_names = sorted(evaluable)
    void_names = sorted(set(full_map) - set(eval_names))
    return eval_names, void_names


def build_class_to_idx(processed_root, space="full"):
    """
    space="full"      : 原始 class_mapping.json 顺序（方案 1/2 用）
    space="reordered" : 可评测类 0..n_eval-1，void 类 n_eval..n_total-1（方案 3 用）
    space="eval_only" : **只保留可评测类**，索引压缩为 0..n_eval-1（方案 4 删类基线用）

    关于 space="eval_only"（方案 4 / 论文表 3 的 D 行）
    ------------------------------------------------
    这是本模块中**唯一真正丢数据**的分支：返回的映射不含 void 类，
    OBWXDataset / collect_samples 会因为 `class_name not in class_to_idx`
    自动跳过 void 类的目录，等价于丢弃 3,203 个类与 48,045 张训练图。
    它必须作为「实践中最常见的处理」被显式设为对照，否则无法回答
    "保留数据（本文）vs 丢弃数据（删类）" 哪一个更好。

    返回 (class_to_idx, info_dict)。
    """
    full = load_full_mapping(processed_root)
    eval_names, void_names = split_eval_void(processed_root, full)
    if space == "full":
        info = {"space": "full", "n_total": len(full), "n_eval": len(eval_names),
                "n_void": len(void_names), "reordered": False}
        return dict(full), info

    if space == "eval_only":
        pruned = {c: i for i, c in enumerate(eval_names)}
        info = {"space": "eval_only", "n_total": len(pruned),
                "n_eval": len(eval_names), "n_void": 0, "reordered": True,
                "dropped_classes": len(void_names)}
        return pruned, info

    if space != "reordered":
        raise ValueError(f"未知 space={space!r}，可选 full / reordered / eval_only")
    ordered = {c: i for i, c in enumerate(eval_names + void_names)}
    info = {"space": "reordered", "n_total": len(ordered),
            "n_eval": len(eval_names), "n_void": len(void_names), "reordered": True}
    return ordered, info


# ============================================================
# 2. 方案 1：评测期掩码
# ============================================================
def build_eval_mask(class_to_idx, eval_names, n_total=None):
    """
    长度 n_total 的 bool 向量：True = 该类在 val/test 里出现过（允许被预测）。

    长度必须与分类头输出维度严格相等 —— 差一位就会整体错位，模型会静默
    屏蔽掉正确类别，因此这里直接断言而不做广播容错。
    """
    n_total = int(n_total if n_total is not None else len(class_to_idx))
    mask = torch.zeros(n_total, dtype=torch.bool)
    hit = 0
    for name in eval_names:
        idx = class_to_idx.get(name)
        if idx is None:
            continue
        if not (0 <= idx < n_total):
            raise ValueError(f"类别 {name!r} 的索引 {idx} 越界（n_total={n_total}）")
        mask[idx] = True
        hit += 1
    if hit == 0:
        raise ValueError("评测掩码全是 False —— 分类头的输出空间与 val/test 完全不重叠，"
                         "请检查 class_to_idx 与 processed_root 是否配套。")
    return mask


def mask_logits(logits, allowed):
    """
    把不被允许的类别置成该 dtype 的最小值。

    为什么不用 -inf / -1e9：BF16/FP16 下 -1e9 会溢出成 -inf 甚至 NaN；
    torch.finfo(dtype).min（FP16 = -65504）是安全下界，且 argmax 语义不变。
    """
    if allowed is None:
        return logits
    allowed = allowed.to(device=logits.device, dtype=torch.bool).view(1, -1)
    if allowed.size(1) != logits.size(1):
        raise ValueError(
            f"评测掩码长度 {allowed.size(1)} 与 logits 类别数 {logits.size(1)} 不一致")
    neg = torch.finfo(logits.dtype).min
    return logits.masked_fill(~allowed, neg)


# ============================================================
# 3. 方案 2：类权向量
# ============================================================
def build_class_weights(class_to_idx, eval_names, w_eval=1.0, w_void=0.3, n_total=None):
    """
    返回一个长度 n_total 的 float32 权重向量：
        可评测类 = w_eval（默认 1.0）
        仅训练类 = w_void（默认 0.3）

    交给 training.losses.build_criterion(type="weighted", class_weights=...) 使用。
    """
    n_total = int(n_total if n_total is not None else len(class_to_idx))
    weights = torch.full((n_total,), float(w_void), dtype=torch.float32)
    n_hit = 0
    for name in eval_names:
        idx = class_to_idx.get(name)
        if idx is None or not (0 <= idx < n_total):
            continue
        weights[idx] = float(w_eval)
        n_hit += 1
    if n_hit == 0:
        raise ValueError("类权向量里一个可评测类都没命中，请检查 class_to_idx。")
    return weights


# ============================================================
# 4. 方案 3：监督对比学习（SupCon）
# ============================================================
class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss（Khosla et al., NeurIPS 2020），支持两种正样本定义。

    pos_mode="view"（本文方法，默认）
        正样本 = **同一张原图经两次独立增强得到的另一个视图**，每个锚点恰有 1 个
        正样本（|P(i)| = 1），与论文 §3.3 的形式化严格一致。该定义不依赖批次内
        同类样本共现，因此在每类仅十余张的少样本条件下依然稳定供给正监督信号。

    pos_mode="label"（原版 SupCon，论文表 3 的 E 行）
        正样本 = 批次内所有**同标签**视图（Khosla et al. 的原始定义）。本项目
        6,650 类、每类十余张，常规 batch 下同类共现概率极低，多数锚点的正样本数
        为 0 —— 这正是论文 §3.2「原版 SupCon 在少样本下失效」这一论断的实证入口。
        本类把「有正样本的锚点比例」记录在 self.last_pos_rate 上，可直接打点到
        训练日志，作为该论断的量化证据。

    Args:
        temperature: 0.05~0.2 常用，越小越"尖锐"
        pos_mode: "view" | "label"
        n_views: view 模式下每张原图的视图数（本项目固定 2）。feat 的排布约定为
                 [全部 view0, 全部 view1]，故索引 i 与 i + N/n_views 互为配对视图。
    """

    def __init__(self, temperature: float = 0.07, pos_mode: str = "view",
                 n_views: int = 2):
        super().__init__()
        if float(temperature) <= 0:
            raise ValueError(f"temperature 必须 > 0，收到 {temperature!r}")
        self.temperature = float(temperature)
        self.pos_mode = str(pos_mode or "view").lower()
        if self.pos_mode not in ("view", "label"):
            raise ValueError(f"pos_mode 必须是 view / label，收到 {pos_mode!r}")
        self.n_views = int(n_views)
        # 诊断量：上一次 forward 中「至少有一个正样本」的锚点比例。
        # label 模式下该比例直接刻画原版 SupCon 的正样本稀缺程度。
        self.last_pos_rate = float("nan")
        self.last_mean_pos = float("nan")

    def forward(self, features, labels, pos_mode=None):
        """
        features: (N, D)，**必须已 L2 归一化**（外部做，避免重复计算）
        labels  : (N,)，可以是重排后的完整标签空间（含 void 类）
        pos_mode: 覆盖构造时的默认值（便于同一 criterion 在消融里切换）
        """
        features = F.normalize(features, dim=1)
        n = features.size(0)
        device = features.device
        mode = str(pos_mode or self.pos_mode).lower()

        sim = torch.matmul(features, features.t()) / self.temperature      # (N, N)
        self_mask = torch.eye(n, dtype=torch.bool, device=device)
        # 分母把自己排除掉；用 finfo.min 而不是 -inf，防止 FP16 溢出
        sim = sim.masked_fill(self_mask, torch.finfo(sim.dtype).min)

        if mode == "view":
            # proj 顺序为 [全部 view0, 全部 view1]（见模型的 forward），
            # 因此第 i 个视图的配对视图索引为 (i + n//n_views) % n。
            b = n // self.n_views
            idx = torch.arange(n, device=device)
            pair = (idx + b) % n
            pos_mask = torch.zeros(n, n, dtype=torch.bool, device=device)
            pos_mask[idx, pair] = True
        elif mode == "label":
            pos_mask = labels.unsqueeze(0).eq(labels.unsqueeze(1)) & (~self_mask)
        else:
            raise ValueError(f"未知 pos_mode={mode!r}，可选 view / label")

        n_pos = pos_mask.sum(dim=1)
        has_pos = n_pos > 0
        self.last_pos_rate = float(has_pos.float().mean().item())
        self.last_mean_pos = float(n_pos.float().mean().item())

        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        per_sample = -(log_prob * pos_mask.float()).sum(dim=1) / n_pos.clamp(min=1)

        if not bool(has_pos.any()):
            # batch 里一个正样本对都没有（例如 batch_size=1，或 label 模式下
            # 批次内无同类共现）：返回 0 而不是 NaN，但仍要挂在计算图上，
            # 否则 torch.clip_grad_norm_ 不会报错而 CE 会失衡。
            return features.sum() * 0.0
        return per_sample[has_pos].mean()


# ============================================================
# 5. 双视图数据集（方案 3 用）
# ============================================================
IMG_EXTS = (".jpg", ".jpeg", ".png")


def collect_samples(root, split, class_to_idx, exts=IMG_EXTS):
    """与 data.dataset.OBWXDataset 同口径地枚举 (path, label)。"""
    split_dir = os.path.join(root, split)
    samples = []
    if not os.path.isdir(split_dir):
        return samples
    for class_name in os.listdir(split_dir):
        class_path = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_path) or class_name not in class_to_idx:
            continue
        idx = class_to_idx[class_name]
        for fname in os.listdir(class_path):
            if os.path.splitext(fname)[1].lower() not in exts:
                continue
            fpath = os.path.join(class_path, fname)
            try:
                if os.path.getsize(fpath) <= 0:      # 与 OBWXDataset 一致：跳过空文件
                    continue
            except OSError:
                continue
            samples.append((fpath, idx))
    return samples


class TwoCropDataset(torch.utils.data.Dataset):
    """
    把同一张图用同一条 train transform **随机跑两遍**，得到两个视图。

    返回:
        crops : (2, C, H, W) —— 堆叠好的两个视图
        label : int

    DataLoader 默认 collate 之后 batch 的形状是 (B, 2, C, H, W)，
    正好是 SupConFusionClassifier.forward 认得的双视图输入。
    """

    def __init__(self, root, split, class_to_idx, transform, exts=IMG_EXTS,
                 drop_void=False, n_eval=None):
        """
        drop_void=True 时只保留 label < n_eval 的样本（论文表 3 的 F 行）。

        F 行的含义是「双增广 SupCon，但负样本池不含 void 类」。由于方案 3 的
        分类头只有 n_eval 维，void 类样本既不参与 CE；若再把它们从对比批次里
        剔除，它们就完全不参与训练 —— 这与「负样本池不含 void 类」严格等价，
        且不需要改动损失函数。因此此处用样本过滤实现，而不是在 loss 里加掩码。
        """
        self.root = root
        self.split = split
        self.class_to_idx = class_to_idx
        self.transform = transform
        samples = collect_samples(root, split, class_to_idx, exts)
        self.drop_void = bool(drop_void)
        if self.drop_void:
            if n_eval is None:
                raise ValueError("drop_void=True 时必须给出 n_eval（可评测类数）")
            n_eval = int(n_eval)
            kept = [s for s in samples if s[1] < n_eval]
            print(f"🧹 双视图数据集已剔除 void 类样本：{len(samples)} → {len(kept)}"
                  f"（负样本池不含仅训练类，对应表 3 的 F 行）")
            samples = kept
        self.samples = samples
        # __getitem__ 依赖 samples 非空；空数据集会让 Dataset 直接失效，
        # 与其在训练时抛出费解的 ZeroDivisionError，不如在构造阶段就拦下。
        if not self.samples:
            raise RuntimeError(f"{split} 划分下没有可用样本，请检查 {root}/{split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fpath, label = self.samples[idx]
        try:
            img = np.array(Image.open(fpath).convert("RGB"))
        except Exception:
            # 与 OBWXDataset 同策略：坏图跳到下一个索引
            return self.__getitem__((idx + 1) % len(self.samples))
        crops = torch.stack([
            self.transform(image=img)["image"],
            self.transform(image=img)["image"],
        ], dim=0)
        return crops, label
