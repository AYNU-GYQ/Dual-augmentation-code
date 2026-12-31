"""
scripts/probe_common.py
=======================
三个「取数脚本」的公共底座：模型构造 / 权重加载 / 特征提取 / 数据装载。

为什么要单独抽出来
------------------
reval_closed_set.py、void_similarity_probe.py、aug_view_probe.py 都需要
「按论文的配置把模型原样搭出来、装上某个 checkpoint 的权重、抽出特征」。
三处各写一遍必然漂移（尤其是骨干 lr 分组与 SupCon 投影头的挂载位置），
所以统一走 training.run_v2.build_model —— 与正式训练**同一条构造路径**。

⚠️ 本模块只做**只读**的事：不写任何训练产物，不改动模型定义。
"""
import os
import sys
from types import SimpleNamespace

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from utils.config import get_config                       # noqa: E402
from training.void_class import (build_class_to_idx, build_eval_mask,  # noqa: E402
                                 split_eval_void, load_full_mapping)


# ------------------------------------------------------------------
# 1. 构造一个「与 run_v2 完全一致」的模型
# ------------------------------------------------------------------
def make_args(model="maxvit_t", scheme=0, **overrides):
    """补齐 run_v2.build_model 需要的字段（其余用 run_v2 的默认值）。"""
    base = dict(
        model=model, scheme=scheme,
        head_type="linear", margin_s=30.0, margin_m=0.35,
        subcenters=1, subcenter_neg_margin=0.5,
        supcon_dim=128, supcon_hidden=256,
        supcon_pos="view", supcon_void_neg=1,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def build_eval_model(model_key, num_classes, scheme=0, eval_mask=None, **overrides):
    """复用 training.run_v2.build_model，保证与训练时的结构逐位一致。"""
    from training.run_v2 import build_model
    return build_model(model_key, int(num_classes),
                       make_args(model=model_key, scheme=scheme, **overrides),
                       eval_mask=eval_mask)


def load_ckpt(model, ckpt_path, device, strict=True):
    """
    装载权重。兼容三种来源：
      * 单卡保存的 state_dict
      * DataParallel 保存的（键带 "module." 前缀）
      * EMA 权重（training/ema.py 保存的是 ema.ema.state_dict()）
    返回 (missing, unexpected) 便于在日志里留痕。
    """
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    first = next(iter(sd.keys()))
    if first.startswith("module."):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=strict)
    return list(missing), list(unexpected)


# ------------------------------------------------------------------
# 2. 通用特征提取（三种骨干结构都要能抽）
# ------------------------------------------------------------------
def _unwrap(model):
    return model.module if hasattr(model, "module") else model


def extract_features(model, x):
    """
    返回 (B, D) 未归一化的骨干/融合特征：
      * SupCon*Classifier   -> projection 前的融合特征（走 .project 的同一条路）
      * MultiBackbone*      -> fuser 输出
      * MaxViTClassifier    -> classifier[:-1] 的扁平特征
    """
    m = _unwrap(model)
    if hasattr(m, "fuser") and hasattr(m, "branches"):
        return m.fuser([b(x) for b in m.branches])
    if hasattr(m, "backbone") and hasattr(m.backbone, "classifier") \
            and hasattr(m.backbone, "stem"):
        fm = m.backbone.stem(x)
        for blk in m.backbone.blocks:
            fm = blk(fm)
        pre = m.backbone.classifier
        # classifier 可能是 Sequential（普通头）或捆束模块（SupCon 头）
        if hasattr(pre, "pre"):                     # _MaxViTHeadWithProj
            return pre.pre(fm)
        return pre[:-1](fm)
    raise RuntimeError(f"无法从 {type(m).__name__} 抽取特征，请补充分支")


def project_features(model, x):
    """L2 归一化投影特征；SupCon 模型走 .project，其余退化为归一化骨干特征。"""
    m = _unwrap(model)
    if hasattr(m, "project"):
        return m.project(x)
    return torch.nn.functional.normalize(extract_features(model, x), dim=1)


def feature_dim(model, img_size=224):
    with torch.no_grad():
        dummy = torch.randn(1, 3, img_size, img_size)
        return int(extract_features(model, dummy).shape[1])


# ------------------------------------------------------------------
# 3. 数据与标签空间
# ------------------------------------------------------------------
def resolve_processed_root(config, override=None):
    root = override or config['data']['processed_root']
    if not os.path.isabs(root):
        root = os.path.join(_ROOT, root)
    return root


def label_space(root, space="full"):
    """返回 (class_to_idx, info, eval_names, void_names)。"""
    c2i, info = build_class_to_idx(root, space)
    full_map = load_full_mapping(root)
    eval_names, void_names = split_eval_void(root, full_map)
    return c2i, info, eval_names, void_names


def void_index_set(c2i, void_names):
    return {c2i[n] for n in void_names if n in c2i}


def eval_mask_vector(c2i, eval_names, n_total):
    return build_eval_mask(c2i, eval_names, n_total=n_total)


def build_eval_loaders(config, c2i, image_size, batch_size, root=None, train=False):
    """
    注意：training.run_v2.build_loaders 读的是 config['data']['processed_root']，
    不认外部传进来的路径 —— 所以 --data-root 必须在这里写回 config，
    否则会静默地去读默认数据根（在冒烟测试上表现为 train 划分 0 样本）。
    """
    from training.run_v2 import build_loaders
    if root:
        config['data']['processed_root'] = root
    tr, va, te = build_loaders(config, c2i, image_size, batch_size, two_crop=False)
    return (tr, va, te) if train else (va, te)
