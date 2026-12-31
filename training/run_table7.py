# -*- coding: utf-8 -*-
"""
training/run_table7.py
======================
论文表 7「与已发表方法对比」的独立训练入口。

隔离铁律（与 docs/待补实验清单_表6表7图8.md §0 一致）
------------------------------------------------------
* **不修改** `training/run_v2.py` 的任何一行。本文件只做两件进程内的事：
    1. 替换 `run_v2.parse_args` 的返回值（注入本文件的参数）；
    2. 替换 `run_v2.get_transform` 的符号（注入已发表方法的增广器）。
  二者都是**进程内 monkeypatch**，落盘文件零改动，故既有 12 组训练结果的可复现性
  不受任何影响。
* 输出**强制**重定向到 `output/table7/`（models / results / logs 三个子目录），
  与既有的 `output/void_class_results/` 物理隔离，绝不覆盖 `best_*.pth`。
* 默认 `--aug-preset ancient`，此时行为与 `python -m training.run_v2` **完全等价**
  （`build_preset_transform("ancient")` 返回 None → 回退到既有增广）。

表 7 的数据处理口径
--------------------
三条已发表管线默认走 **scheme 4（删类基线）**：分类头 3,447 维、void 类 3,203 个
及其 48,045 张图不参与训练。理由：这是「已有方法」应有的起点——它们都没有本文的
void 负样本池机制；若给它们用 scheme 3，等于把本文的贡献送给对方。

例外：**EASY 行**若开 `--joint-contrast 1`，则必须有 SupCon 投影头，
故内部切到 `scheme 3 + --supcon-void-neg 0 + --supcon-pos view`（与表 3 的 F 行同构）。
此时其数据使用与 FFD / Orc-Bert 两行**一致**（void 类样本都不参与训练，
见 run_v2.py:369 的注释），差异仅为「是否叠加联合对比损失」与「增广算子族」——
这正是待比较的因素。脚本会显式打印该提示并写入结果 JSON，供表注引用。

用法
----
    CUDA_VISIBLE_DEVICES=0 python -m training.run_table7 \\
        --aug-preset ffd     --joint-contrast 0 --model maxvit_t --epochs 80 --seed 42 --tag t7_ffd

    CUDA_VISIBLE_DEVICES=0 python -m training.run_table7 \\
        --aug-preset orcbert --joint-contrast 0 --model maxvit_t --epochs 80 --seed 42 --tag t7_orcbert

    CUDA_VISIBLE_DEVICES=0 python -m training.run_table7 \\
        --aug-preset easy    --joint-contrast 1 --model maxvit_t --epochs 80 --seed 42 --tag t7_easy

训完用**既有的**复评脚本评测（不新写），并显式传入训练期导出的类别映射
（候选①消费端，--class-map 为默认 None 的可选项，不传则复评行为完全不变）：

    CUDA_VISIBLE_DEVICES=0 python scripts/reval_eval_head.py \\
        --ckpt output/table7/models/best_maxvit_t_t7_ffd_.pth \\
        --model maxvit_t --scheme 4 \\
        --class-map output/table7/class_map_t7_ffd.json --tag t7_ffd

    CUDA_VISIBLE_DEVICES=0 python scripts/reval_eval_head.py \\
        --ckpt output/table7/models/best_maxvit_t_t7_orcbert_.pth \\
        --model maxvit_t --scheme 4 \\
        --class-map output/table7/class_map_t7_orcbert.json --tag t7_orcbert

    CUDA_VISIBLE_DEVICES=0 python scripts/reval_eval_head.py \\
        --ckpt output/table7/models/best_maxvit_t_t7_easy_.pth \\
        --model maxvit_t --scheme 3 \\
        --class-map output/table7/class_map_t7_easy.json --tag t7_easy
"""
import os
import sys
import json
import datetime
import argparse

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import training.run_v2 as rv                                          # noqa: E402
from data.published_augment import build_preset_transform, PRESETS     # noqa: E402
from training.void_class import build_class_to_idx                     # noqa: E402

DEFAULT_OUT = os.path.join(_ROOT, "output", "table7")


def parse_args():
    ap = argparse.ArgumentParser(description="表 7：已发表方法的独立训练入口")
    # ---- 本文件新增 ----
    ap.add_argument("--aug-preset", choices=list(PRESETS), default="ancient",
                    help="ancient=既有增广（等价于 run_v2 默认行为）；"
                         "ffd / orcbert / easy=表 7 三条已发表管线")
    ap.add_argument("--joint-contrast", type=int, choices=[0, 1], default=0,
                    help="1=叠加联合对比损失（EASY 行）。需要投影头，"
                         "会自动切到 scheme 3 + --supcon-void-neg 0")
    ap.add_argument("--orcbert-pretrain", type=int, choices=[0, 1], default=0,
                    help="1=先做 Orc-Bert 的自监督策略预训练。"
                         "当前未实现，显式报错而非静默降级")
    # ---- 与 run_v2 同名同义（缺省值逐项对齐）----
    ap.add_argument("--scheme", type=int, choices=[0, 1, 2, 3, 4], default=4)
    ap.add_argument("--model", choices=["fusion", "maxvit_t"], default="maxvit_t")
    ap.add_argument("--void-weight", type=float, default=0.3)
    ap.add_argument("--supcon-weight", type=float, default=0.5)
    ap.add_argument("--supcon-temp", type=float, default=0.07)
    ap.add_argument("--supcon-dim", type=int, default=128)
    ap.add_argument("--supcon-hidden", type=int, default=256)
    ap.add_argument("--supcon-pos", choices=["view", "label"], default="view")
    ap.add_argument("--supcon-void-neg", type=int, choices=[0, 1], default=0)
    ap.add_argument("--aug-alpha", type=float, default=1.0)
    ap.add_argument("--head-type", default="linear",
                    choices=["linear", "cosine", "cosface", "arcface"])
    ap.add_argument("--margin-s", type=float, default=30.0)
    ap.add_argument("--margin-m", type=float, default=0.35)
    ap.add_argument("--subcenters", type=int, default=1)
    ap.add_argument("--subcenter-neg-margin", type=float, default=0.5)
    ap.add_argument("--wd", type=float, default=None)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--drop-path", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="t7_run")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    return ap.parse_args()


def _warn(msg):
    print(msg)


# ------------------------------------------------------------------
# 训练期类别映射导出（候选①：修复复评错位）
# ------------------------------------------------------------------
def _resolve_processed_root():
    """与 run_v2.main 完全一致的数据根解析（config['data']['processed_root']）。"""
    from utils.config import get_config
    cfg = get_config()
    root = cfg['data']['processed_root']
    if not os.path.isabs(root):
        root = os.path.join(_ROOT, root)
    return root


def _space_for(scheme, supcon_void_neg):
    """严格同步 run_v2.main (L367-374)：保证导出的映射 == 训练实际使用的映射。

    若 run_v2 的 space 选择逻辑改动，此处必须一并更新，否则导出的映射会
    与训练错位，反而引入新的复评偏差。
    """
    if scheme == 4:
        return "eval_only"
    if scheme == 3 and supcon_void_neg == 0:
        return "eval_only"
    if scheme == 3:
        return "reordered"
    return "full"


def export_class_map(tag, scheme, supcon_void_neg, out_dir):
    """导出训练期**实际**使用的类别→索引映射，供复评经 --class-map 精确复用。

    背景（表 7 复评错位）：复评脚本默认用 build_class_to_idx(root, space)
    重新推导类别顺序；只要训练副本与复评副本的 class_mapping.json 或划分目录
    存在任何不一致，重推导出的顺序就会与训练时错位，典型症状是复评准确率
    跌到随机水平（FFD / Orc-Bert 两行曾出现 0.04% / 0.05%）。

    此处把训练时**实际**使用的 class_to_idx 落盘（与 run_v2 同一函数、同一
    数据根、同一 space），复评时原样加载，从而与任意「重推导」差异彻底解耦。
    该文件随训练产物一并进入 output/table7/，与既有资产物理隔离。
    """
    root = _resolve_processed_root()
    space = _space_for(scheme, supcon_void_neg)
    c2i, info = build_class_to_idx(root, space)
    idx_to_name = {int(i): str(n) for n, i in c2i.items()}
    eval_names = [idx_to_name[i] for i in range(info["n_eval"])]
    void_names = [idx_to_name[i] for i in range(info["n_eval"], info["n_total"])]
    head_classes = info["n_eval"] if scheme in (3, 4) else info["n_total"]
    os.makedirs(out_dir, exist_ok=True)
    fpath = os.path.join(out_dir, f"class_map_t7_{tag}.json")
    payload = {
        "tag": tag,
        "scheme": int(scheme),
        "supcon_void_neg": int(supcon_void_neg),
        "space": space,
        "head_classes": int(head_classes),
        "n_total": int(info["n_total"]),
        "n_eval": int(info["n_eval"]),
        "n_void": int(info.get("n_void", 0)),
        "eval_names": eval_names,
        "void_names": void_names,
        "class_to_idx": {str(n): int(i) for n, i in c2i.items()},
        "data_root": root,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"✅ 已导出训练期类别映射: {fpath} "
          f"(space={space}, head={head_classes}, eval={len(eval_names)})")
    return fpath


def main():
    args = parse_args()

    if args.orcbert_pretrain:
        raise NotImplementedError(
            "Orc-Bert 的自监督策略预训练阶段尚未实现。\n"
            "  原论文的增广器是**学出来的**（先在大规模未标注字形上自监督预训练，\n"
            "  再用学到的策略生成视图）。当前只复现了「算子族 + 随机策略采样」这一层。\n"
            "  若直接跑，得到的是 Orc-Bert 的**降级版**，不能标注为原文方法。\n"
            "  处置：① 实现自监督预训练后再跑；② 或按 --aug-preset orcbert 跑并在\n"
            "  表注中明确标注「部分复现：不含自监督策略学习阶段」。")

    # ---- 联合对比损失需要投影头 → 强制切到 scheme 3 + void_neg 0 ----
    scheme = args.scheme
    supcon_void_neg = args.supcon_void_neg
    joint_note = "未启用联合对比损失"
    if args.joint_contrast:
        if scheme != 3:
            _warn(f"⚠️ --joint-contrast 1 需要 SupCon 投影头，"
                  f"scheme 由 {scheme} 自动切换为 3")
            scheme = 3
        if supcon_void_neg != 0:
            _warn("⚠️ --joint-contrast 1 下 void 类不进负样本池"
                  "（EASY 无 void 类概念），--supcon-void-neg 由 "
                  f"{supcon_void_neg} 自动切换为 0")
            supcon_void_neg = 0
        joint_note = ("EASY 的联合对比损失：scheme 3 + --supcon-void-neg 0 "
                      "（与表 3 F 行同构）；void 类样本不参与训练，"
                      "与 FFD / Orc-Bert 两行的数据使用一致")

    if args.aug_preset == "ancient":
        _warn("⚠️ --aug-preset ancient：本轮与 `python -m training.run_v2` 完全等价，"
              "不产出表 7 所需的新证据。请显式指定 ffd / orcbert / easy。")

    # ---- 进程内注入增广器（不改动 run_v2.py 的任何落盘内容）----
    preset = args.aug_preset
    _orig_get_transform = rv.get_transform

    def _patched_get_transform(train=True, image_size=224, ancient_cfg=None,
                               gray_norm=False, resize_mode="resize"):
        tf = build_preset_transform(preset, image_size, None, gray_norm, resize_mode)
        if train and tf is not None:
            return tf
        # 其余情况（val/test，或 preset=ancient）一律走既有实现
        return _orig_get_transform(train=train, image_size=image_size,
                                   ancient_cfg=ancient_cfg, gray_norm=gray_norm,
                                   resize_mode=resize_mode)

    rv.get_transform = _patched_get_transform

    ns = argparse.Namespace(
        scheme=scheme,
        model=args.model,
        void_weight=args.void_weight,
        supcon_weight=args.supcon_weight,
        supcon_temp=args.supcon_temp,
        supcon_dim=args.supcon_dim,
        supcon_hidden=args.supcon_hidden,
        supcon_pos=args.supcon_pos,
        supcon_void_neg=supcon_void_neg,
        aug_alpha=args.aug_alpha,
        head_type=args.head_type,
        margin_s=args.margin_s,
        margin_m=args.margin_m,
        subcenters=args.subcenters,
        subcenter_neg_margin=args.subcenter_neg_margin,
        wd=args.wd,
        lr=args.lr,
        drop_path=args.drop_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        seed=args.seed,
        tag=args.tag,
        data_root=args.data_root,
        out_dir=args.out_dir,
    )
    rv.parse_args = lambda: ns

    out_dir = os.path.abspath(args.out_dir)
    print("=" * 70)
    print("表 7 训练入口（独立输出，不触碰既有资产）")
    print(f"  aug-preset     = {args.aug_preset}")
    print(f"  joint-contrast = {args.joint_contrast}")
    print(f"  scheme         = {scheme}   supcon_void_neg = {supcon_void_neg}")
    print(f"  note           = {joint_note}")
    print(f"  out-dir        = {out_dir}")
    print("=" * 70)

    # ---- 导出训练期实际使用的类别映射（候选①；先于训练落盘，与训练同根同 space）----
    map_path = export_class_map(args.tag, scheme, supcon_void_neg, out_dir)

    rv.main()

    # ---- 把表 7 专属元信息补写进结果 JSON（rv.main 已写出该文件）----
    fname = f"result_{args.model}_{args.tag}_s{args.seed}.json"
    fpath = os.path.join(out_dir, "results", fname)
    if not os.path.exists(fpath):
        _warn(f"⚠️ 未找到结果文件 {fpath}，元信息未补写")
        return
    with open(fpath, "r", encoding="utf-8") as f:
        res = json.load(f)
    res.update({
        "t7_aug_preset": args.aug_preset,
        "t7_joint_contrast": int(args.joint_contrast),
        "t7_scheme": scheme,
        "t7_supcon_void_neg": supcon_void_neg,
        "t7_note": joint_note,
        "t7_out_dir": out_dir,
        "t7_class_map": map_path,
    })
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"✅ 已补写表 7 元信息: {fpath}")


if __name__ == "__main__":
    main()
