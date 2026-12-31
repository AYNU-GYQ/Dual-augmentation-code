"""
training/run_v2.py
==================
OBWX「仅训练类（void class）」三方案实验启动器。

🆕 2026-10-22 变更（应论文预审委员会要求）
------------------------------------------
新增三条对照，对应论文表 3 的 D / E / F 行。此前它们在附录 B 里被标为「代码待补」，
现已全部落地：

    --scheme 4              删类基线（D 行）：真正丢弃 3,203 个 void 类及 48,045 张图。
                            实践中最常见的处理，也是唯一能回答「保留数据 vs 丢弃」的对照。
    --scheme 3 --supcon-pos label
                            原版 SupCon（E 行）：正样本退回「批次内同类共现」的经典
                            定义，走单视图批次、不使用双增广。用于实证 §3.2 的失效论断。
                            结果 JSON 里的 supcon_pos_rate 即「有正样本的锚点比例」。
    --scheme 3 --supcon-void-neg 0
                            双增广 SupCon 但负样本池不含 void 类（F 行）。与本文 G 行
                            唯一的区别就是负样本池里有没有那 3,203 个类，
                            故 Δ_void = G − F 可隔离负样本池的边际贡献。

同时把 SupCon 的正样本定义显式化为两种模式（view = 本文 / label = 原版），
修正了此前「代码按标签取正样本、论文按配对视图取正样本」的口径不一致。

🔙 已还原（2026-10-08）
----------------------
上一版本提供一个 `--restrict evaluable` 开关，把 6650 类裁剪到 3447 类并丢弃
48,045 张训练图。该分支曾被用户否决并移除；如今以 `--scheme 4` 的形式**作为对照
重新引入**——它不再是要采用的方案，而是被本文方法（保留数据、改作负样本）比较的基线。

问题背景（实测）
----------------
    train : 6650 类 / 118,359 张
    val   : 3447 类 /   9,539 张
    test  : 3447 类 /  12,583 张
    **3,203 个类（48.2%）在验证/测试集中一张样本都没有**，却占用了 48,045 张训练图。

10.7 实测：MaxViT-T 75.17 / MaxViT+ConvNeXt 75.21 → 融合只 +0.04pt，
训练 ~97% vs 验证 ~76%（泛化间隙 21 点）。瓶颈是"过拟合 + 48% 输出空间是死通道"，
不是容量不够。

四个对照组（单变量纪律：一次只改一件事）
----------------------------------------
    --scheme 0   基线复现：6650 类全开，推理期不屏蔽（应与 10.7 的 75.21 对齐）
    --scheme 1   双分类头：训练 6650 类全参与；推理期把 3203 个不可评测类的
                 logits 置为 -inf，softmax 只在 3447 类上做。
                 ✅ 同一个 checkpoint 下精度单调不降（argmax 被禁的那部分本来必错）
    --scheme 2   方案 1 + 训练期类权：可评测类权重 1.0，仅训练类权重 --void-weight
                 （默认 0.3），减少表征容量被不可评测字形挤占。
    --scheme 3   分类头缩到 3447 类并与 val/test 对齐（彻底消除 48% 死权重行）；
                 3203 类的 48,045 张图不再参与 CE，改为 SupCon 对比学习的负样本，
                 专门用来把 3447 个形近字形的边界拉开。
                 ⚠️ 走独立训练器 training/train_supcon.py（view 模式下 batch 会 ×2）
                 ✅ 现已支持 --model maxvit_t（单骨干 SupCon 由 SupConMaxViTClassifier 承担）
    --scheme 4   删类基线（D 行）：丢弃 3,203 个 void 类及 48,045 张图，分类头 3447。
                 ⚠️ 这是本文件里唯一真正丢数据的路径，仅作对照，不是所提方法。

用法（GPU 机器，项目根目录 F:\\OBWX）
--------------------------------------
  :: 对照组，建议按此顺序跑
  python -m training.run_v2 --scheme 0 --tag base
  python -m training.run_v2 --scheme 1 --tag s1_mask
  python -m training.run_v2 --scheme 2 --void-weight 0.3 --tag s2_w03
  python -m training.run_v2 --scheme 3 --supcon-weight 0.5 --tag s3_supcon

  :: 单骨干基线也跑同样的处理，才能公平对比「融合到底有没有用」
  python -m training.run_v2 --model maxvit_t --scheme 1 --tag s1_mask_base

  :: 表 3 的 D / E / F 三行（论文审稿要求的对照）
  python -m training.run_v2 --scheme 4 --model maxvit_t --tag s4_prune_single
  python -m training.run_v2 --scheme 3 --model maxvit_t --supcon-pos label    --tag s3_e_inbatch_single
  python -m training.run_v2 --scheme 3 --model maxvit_t --supcon-void-neg 0   --tag s3_f_novoid_single

  :: 叠加（可选，正交于三方案）
  python -m training.run_v2 --scheme 2 --head-type cosface --wd 0.05 --drop-path 0.1

结果写入独立的 --out-dir（默认 output/void_class_results），
绝不覆盖 output/results、output/models 与任何原始权重。
"""
import os
import sys
import json
import argparse
import datetime

# ============================================================
# 路径引导（与 training/run_study.py 一致）
# ============================================================
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)


def _ensure_project_root_on_syspath():
    for root in dict.fromkeys([_PROJECT_ROOT, os.path.abspath(os.getcwd())]):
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


_PROJECT_ROOT = _ensure_project_root_on_syspath()

import torch                                              # noqa: E402
from torch.utils.data import DataLoader                   # noqa: E402

from utils.config import get_config                       # noqa: E402
from utils.seed import set_seed                           # noqa: E402
from data.dataset import OBWXDataset, get_transform       # noqa: E402
from training.void_class import (build_class_to_idx, build_eval_mask,
                                 build_class_weights, TwoCropDataset,
                                 split_eval_void, load_full_mapping)
from training.train import train_model                    # noqa: E402


# ============================================================
# 与 10.7 / benchmark.py 逐项对齐的主配方（唯一变量才可信）
# ============================================================
FUSION_RECIPE = {
    "backbones": ["MaxViT-T", "ConvNeXt-Tiny"],
    "fusion": "concat",
    "levels": "last",
    "proj_dim": 256,
    "pretrained": True,
    "freeze_strategy": "full",
    "hidden_dims": [512, 256],
    "dropout_rates": [0.2, 0.1],
    "activation": "gelu",
    "lr_scale_backbone": 1.0,
    "lr_scale_head": 1.0,
}
MAXVIT_T_RECIPE = {
    "freeze_strategy": "full",
    "hidden_dims": [512, 256],
    "dropout_rates": [0.2, 0.1],
    "activation": "gelu",
    "lr_scale_backbone": 1.0,
    "lr_scale_head": 1.0,
}
MAIN_SCHEDULER = {
    "type": "CosineWarmRestarts", "T_0": 8, "T_mult": 2,
    "eta_min": 1e-7, "per_batch": False,
}


# ============================================================
# 数据加载
# ============================================================
def _transforms(config, image_size):
    aug_cfg = config.get('augmentation', {})
    common = dict(ancient_cfg=aug_cfg.get('ancient', None),
                  gray_norm=aug_cfg.get('gray_norm', False),
                  resize_mode=aug_cfg.get('resize_mode', 'resize'))
    train_tf = get_transform(train=True, image_size=image_size, **common)
    eval_tf = get_transform(train=False, image_size=image_size, **common)
    return train_tf, eval_tf


def build_loaders(config, class_to_idx, image_size, batch_size,
                  two_crop=False):
    """复刻 data.dataset.get_dataloaders，但允许注入自定义 class_to_idx / 双视图。"""
    processed_root = config['data']['processed_root']
    if not os.path.isabs(processed_root):
        processed_root = os.path.join(_PROJECT_ROOT, processed_root)

    train_tf, eval_tf = _transforms(config, image_size)
    exts = config.get('image_extensions', None)

    if two_crop:
        train_ds = TwoCropDataset(processed_root, "train", class_to_idx, train_tf)
    else:
        train_ds = OBWXDataset(processed_root, "train", class_to_idx,
                               train_tf, exts, image_size)
    val_ds = OBWXDataset(processed_root, "val", class_to_idx,
                         eval_tf, exts, image_size)
    test_ds = OBWXDataset(processed_root, "test", class_to_idx,
                          eval_tf, exts, image_size)

    pin = bool(config['training'].get('pin_memory', True)) and torch.cuda.is_available()
    num_workers = 0 if os.name == "nt" else int(config['training'].get('num_workers', 0))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin)

    print(f"📦 Train={len(train_ds)} | Val={len(val_ds)} | Test={len(test_ds)} "
          f"| Classes(head)={len(class_to_idx)} | img={image_size} "
          f"| two_crop={two_crop}")
    return train_loader, val_loader, test_loader


# ============================================================
# 模型构造
# ============================================================
def build_model(model_key, num_classes, args, eval_mask=None):
    from models.void_class_models import (EvalMaskedFusion, EvalMaskedMaxViT,
                                          SupConFusionClassifier,
                                          SupConMaxViTClassifier)

    common = {
        "head_type": args.head_type,
        "margin_scale": args.margin_s,
        "margin_m": args.margin_m,
        "num_subcenters": args.subcenters,
        "subcenter_neg_margin": args.subcenter_neg_margin,
    }
    if model_key == "fusion":
        if args.scheme == 3:
            cfg = dict(FUSION_RECIPE)
            cfg.update(common)
            cfg.update({"supcon_dim": args.supcon_dim,
                        "supcon_hidden": args.supcon_hidden})
            return SupConFusionClassifier(num_classes, cfg)
        cfg = dict(FUSION_RECIPE)
        cfg.update(common)
        cfg.update({"eval_mask": eval_mask,
                    "eval_mask_enabled": args.scheme in (1, 2)})
        return EvalMaskedFusion(num_classes, cfg)

    if model_key == "maxvit_t":
        if args.scheme == 3:
            cfg = dict(MAXVIT_T_RECIPE)
            cfg.update(common)
            cfg.update({"supcon_dim": args.supcon_dim,
                        "supcon_hidden": args.supcon_hidden})
            return SupConMaxViTClassifier(num_classes, cfg)
        cfg = dict(MAXVIT_T_RECIPE)
        cfg.update({"eval_mask": eval_mask,
                    "eval_mask_enabled": args.scheme in (1, 2)})
        return EvalMaskedMaxViT(num_classes, cfg)

    raise SystemExit(f"未知 --model {model_key!r}，可选 fusion / maxvit_t")


def apply_drop_path(model, drop_path):
    """给骨干挂随机深度。融合模型要逐个分支挂。"""
    if not drop_path or drop_path <= 0:
        return 0
    from models.maxvit_v2 import set_stochastic_depth
    if hasattr(model, "branches"):
        targets = [b.backbone for b in model.branches]
    elif hasattr(model, "backbone"):
        targets = [model.backbone]
    else:
        targets = []
    n = 0
    for bb in targets:
        try:
            set_stochastic_depth(bb, float(drop_path))
            n += 1
        except Exception as exc:
            print(f"⚠️ drop_path 施加失败（忽略）: {type(exc).__name__}: {exc}")
    if n:
        print(f"🌲 drop_path={drop_path} applied to {n} backbone(s)")
    return n


# ============================================================
# 主流程
# ============================================================
def parse_args():
    ap = argparse.ArgumentParser(description="OBWX 仅训练类（void class）三方案实验")
    ap.add_argument("--scheme", type=int, choices=[0, 1, 2, 3, 4], default=0,
                    help="0=基线 1=推理期掩码 2=掩码+类权损失 3=SupCon负样本 "
                         "4=删类基线(丢弃3203个void类及其48045张图)")
    ap.add_argument("--model", choices=["fusion", "maxvit_t"], default="fusion")

    # ---- 方案 2 ----
    ap.add_argument("--void-weight", type=float, default=0.3,
                    help="仅训练类的 CE 权重（可评测类固定 1.0）")
    # ---- 方案 3 ----
    ap.add_argument("--supcon-weight", type=float, default=0.5)
    ap.add_argument("--supcon-temp", type=float, default=0.07)
    ap.add_argument("--supcon-dim", type=int, default=128)
    ap.add_argument("--supcon-hidden", type=int, default=256)
    # 论文表 3 的 E / F 两行（消融开关）
    ap.add_argument("--supcon-pos", choices=["view", "label"], default="view",
                    help="view=本文：同一原图的双视图互为正样本（默认）；"
                         "label=原版 SupCon：批次内同标签样本为正样本（表3 E行，"
                         "走单视图批次，用于实证原版 SupCon 在少样本下失效）")
    ap.add_argument("--supcon-void-neg", type=int, choices=[0, 1], default=1,
                    help="1=负样本池含全部 void 类（本文，默认）；"
                         "0=负样本池不含 void 类（表3 F行，用于隔离负样本池贡献）")
    # 论文 §5.1「增广强度消融」的旋钮：只缩放幅度，不改算子组合与触发概率
    ap.add_argument("--aug-alpha", type=float, default=1.0,
                    help="古文字增强的强度系数（缩放 rotate/elastic/grid 等幅度键，"
                         "不缩放 *_prob）。用于 §5.1 的强度扫描消融")

    # ---- 正交开关（可选）----
    ap.add_argument("--head-type", default="linear",
                    choices=["linear", "cosine", "cosface", "arcface"])
    ap.add_argument("--margin-s", type=float, default=30.0)
    ap.add_argument("--margin-m", type=float, default=0.35)
    ap.add_argument("--subcenters", type=int, default=1)
    ap.add_argument("--subcenter-neg-margin", type=float, default=0.5)
    ap.add_argument("--wd", type=float, default=None,
                    help="权重衰减（默认沿用 config 的 1e-5）")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--drop-path", type=float, default=0.0)

    # ---- 训练 ----
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="方案 3 会自动减半（一个 batch 内含两个视图）")
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--data-root", default=None,
                    help="覆盖 config.data.processed_root（多份数据集 / 冒烟测试用）")
    ap.add_argument("--out-dir", default=os.path.join(
        _PROJECT_ROOT, "output", "void_class_results"))
    return ap.parse_args()


def main():
    args = parse_args()
    config = get_config()
    set_seed(args.seed)

    if args.data_root:
        config['data']['processed_root'] = args.data_root
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.img_size:
        config['augmentation']['train']['image_size'] = args.img_size
        config['augmentation']['val']['image_size'] = args.img_size

    # ---- 增广强度系数（§5.1 消融）：只缩放幅度，不动触发概率 ----
    aug_alpha = float(args.aug_alpha)
    if abs(aug_alpha - 1.0) > 1e-12:
        from data.ancient_augment import scale_ancient_cfg
        scaled, applied = scale_ancient_cfg(
            config.get('augmentation', {}).get('ancient', None), aug_alpha)
        if scaled is not None:
            config['augmentation']['ancient'] = scaled
            print(f"🎚️ 增广强度 ×{aug_alpha}（缩放 {len(applied)} 个幅度键："
                  f"{', '.join(applied[:5])}{'…' if len(applied) > 5 else ''}）")

    processed_root = config['data']['processed_root']
    if not os.path.isabs(processed_root):
        processed_root = os.path.join(_PROJECT_ROOT, processed_root)

    image_size = int(args.img_size or config['augmentation']['train']['image_size'])
    bs = int(args.batch_size or config['training']['batch_size'])

    # ================= 标签空间 =================
    # 方案 0/1/2/3 都不删类、不丢图（void 类始终参与训练）；
    # 只有两处例外：
    #   * 方案 4（删类基线，表3 D行）：真正丢弃 void 类目录；
    #   * 方案 3 + --supcon-void-neg 0（表3 F行）：负样本池不含 void 类，
    #     等价于把 void 样本从训练批次里剔除（分类头本就只有 n_eval 维，
    #     剔除后它们完全不参与训练，与该 ablation 的定义严格等价）。
    if args.scheme == 4:
        space = "eval_only"
    elif args.scheme == 3 and args.supcon_void_neg == 0:
        space = "eval_only"
    elif args.scheme == 3:
        space = "reordered"
    else:
        space = "full"
    class_to_idx, info = build_class_to_idx(processed_root, space)
    full_map = load_full_mapping(processed_root)
    eval_names, void_names = split_eval_void(processed_root, full_map)

    head_classes = info["n_eval"] if args.scheme in (3, 4) else info["n_total"]

    eval_mask = None
    if args.scheme in (1, 2):
        eval_mask = build_eval_mask(class_to_idx, eval_names, n_total=head_classes)
        print(f"🎭 屏蔽 {int((~eval_mask).sum())} / {eval_mask.numel()} 个不可评测类"
              f"（仅推理期生效）")
    if args.scheme == 2:
        weights = build_class_weights(class_to_idx, eval_names,
                                      w_eval=1.0, w_void=args.void_weight,
                                      n_total=head_classes)
        config['loss'] = {"type": "weighted",
                          "class_weights": [float(x) for x in weights],
                          "label_smoothing": float(
                              config.get('loss', {}).get('label_smoothing', 0.1))}
        print(f"⚖️ 类权：可评测 1.0 × {info['n_eval']} 类 | "
              f"仅训练 {args.void_weight} × {info['n_void']} 类")

    # 间隔头需要硬标签，与 Mixup 的软标签冲突 → 自动关闭并留痕
    if args.head_type != "linear" and config.get('mixup', {}).get('enabled', False):
        config['mixup']['enabled'] = False
        print("⚠️ 启用间隔头，已自动关闭 Mixup（间隔需要硬标签）")

    # 双视图只用于本文的 view 模式；原版 SupCon 对照（label）走单视图批次
    two_crop = (args.scheme == 3 and args.supcon_pos == "view")
    if two_crop:
        # 双视图让一次前向的样本数翻倍
        bs = max(1, bs // 2)
        print(f"🔗 方案 3（view 模式）：batch_size 自动减半为 {bs}"
              f"（batch 内含 2 个视图）")

    # ---------------- 独立输出目录 ----------------
    out_dir = os.path.abspath(args.out_dir)
    config['output']['model_save_path'] = os.path.join(out_dir, "models")
    config['output']['results_path'] = os.path.join(out_dir, "results")
    config['output']['logs_path'] = os.path.join(out_dir, "logs")
    for k in ("model_save_path", "results_path", "logs_path"):
        os.makedirs(config['output'][k], exist_ok=True)

    train_loader, val_loader, test_loader = build_loaders(
        config, class_to_idx, image_size, bs, two_crop=two_crop)

    model = build_model(args.model, head_classes, args, eval_mask=eval_mask)
    apply_drop_path(model, args.drop_path)

    optimizer_config = {
        "type": "AdamW",
        "lr": args.lr,
        "weight_decay": args.wd if args.wd is not None
                        else config['optimizer']['weight_decay'],
        "lr_scale_backbone": 1.0,
        "lr_scale_head": 1.0,
    }

    print("=" * 70)
    print("OBWX void-class scheme run")
    print(f"  scheme    = {args.scheme}   model={args.model}")
    print(f"  space     = {info['space']} | total={info['n_total']} "
          f"eval={info['n_eval']} void={info['n_void']}")
    print(f"  head dim  = {head_classes}")
    if args.scheme == 2:
        print(f"  void loss weight = {args.void_weight}")
    if args.scheme == 3:
        print(f"  supcon    = weight {args.supcon_weight} | T {args.supcon_temp} "
              f"| dim {args.supcon_dim}")
        print(f"  supcon    = pos_mode {args.supcon_pos}（{'双视图' if two_crop else '单视图'}）"
              f" | void_neg {args.supcon_void_neg}")
    if args.scheme == 4:
        print(f"  ⚠️ 删类基线：已丢弃 {info.get('dropped_classes', 0)} 个 void 类，"
              f"标签空间压缩为 {info['n_total']} 类（不参与 SupCon）")
    print(f"  head      = {args.head_type} (s={args.margin_s}, m={args.margin_m}, "
          f"K={args.subcenters})")
    print(f"  wd        = {optimizer_config['weight_decay']}   "
          f"drop_path={args.drop_path}   mixup={config.get('mixup', {}).get('enabled', False)}")
    print(f"  epochs    = {config['training']['epochs']}  lr={args.lr}  "
          f"bs={bs}  seed={args.seed}")
    print(f"  out       = {out_dir}")
    print("=" * 70)

    tag = args.tag or f"scheme{args.scheme}"
    model_name = f"{args.model}[{tag}]"

    if args.scheme == 3:
        from training.train_supcon import train_supcon
        result = train_supcon(
            model=model, model_name=model_name,
            train_loader=train_loader, val_loader=val_loader,
            test_loader=test_loader, config=config,
            optimizer_config=optimizer_config,
            scheduler_config=MAIN_SCHEDULER, enhance=None,
            supcon_temperature=args.supcon_temp,
            supcon_weight=args.supcon_weight,
            supcon_pos_mode=args.supcon_pos,
            two_crop=two_crop,
        )
    else:
        result = train_model(
            model=model, model_name=model_name,
            train_loader=train_loader, val_loader=val_loader,
            test_loader=test_loader, config=config,
            optimizer_config=optimizer_config,
            scheduler_config=MAIN_SCHEDULER, enhance=None,
        )
    if result is None:
        print("❌ 训练失败（返回 None），未写出结果。")
        sys.exit(1)

    result.update({
        "vc_scheme": args.scheme,
        "vc_model": args.model,
        "vc_tag": tag,
        "vc_space": info["space"],
        "vc_n_total": info["n_total"],
        "vc_n_eval": info["n_eval"],
        "vc_n_void": info["n_void"],
        "vc_head_dim": head_classes,
        "vc_void_weight": args.void_weight if args.scheme == 2 else None,
        "vc_supcon_weight": args.supcon_weight if args.scheme == 3 else None,
        "vc_supcon_temp": args.supcon_temp if args.scheme == 3 else None,
        "vc_supcon_pos": args.supcon_pos if args.scheme == 3 else None,
        "vc_supcon_void_neg": args.supcon_void_neg if args.scheme == 3 else None,
        "vc_two_crop": two_crop,
        "vc_aug_alpha": aug_alpha,
        "vc_n_train_samples": len(train_loader.dataset),
        "vc_head_type": args.head_type,
        "vc_weight_decay": optimizer_config['weight_decay'],
        "vc_drop_path": args.drop_path,
        "vc_seed": args.seed,
        "vc_epochs": config['training']['epochs'],
        "vc_batch_size": bs,
        "vc_img_size": image_size,
        "vc_finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
    })

    fname = f"result_{args.model}_{tag}_s{args.seed}.json"
    fpath = os.path.join(config['output']['results_path'], fname)
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"✅ 结果已写出: {fpath}")
    print(f"   test={result['test_accuracy']:.4f}  "
          f"val={result['best_val_accuracy']:.4f}  f1={result['f1_score']:.4f}")


if __name__ == "__main__":
    main()
