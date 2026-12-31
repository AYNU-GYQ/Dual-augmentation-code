#!/usr/bin/env python
# data/void_coverage_ablation.py
# ======================================================================
# 负样本类别覆盖量梯度消融 —— 纯数据预处理（不改动 run_v2.py / void_class.py）。
#
# 设计（对应论文 C2 的 M1「扩大负样本类别覆盖」机制主张）：
#   保持负样本总张数恒定（= 全部 3,203 个 void 类在 train/ 下的自然总张数 48,045），
#   只改变「作为 SupCon 负样本池的 void 类覆盖比例」c ∈ {0.25, 0.5, 0.75, 1.0}：
#     · 选出 ⌊c·3203⌋ 个 void 类（按排序后的类名确定性取前 k 个）；
#     · 在选中的类内**比例过采样**，使选中类的 train 图总数仍 = 48,045。
#   这样训练时批次里的 void 负样本来自更少/更多「不同类别」，而负样本总张数不变，
#   从而把「类别覆盖」从「负样本数量」中分离出来（隔离铁律：不动训练代码）。
#
# 产出：在 --out-dir 下为每个覆盖比例建一个数据根 cov_<c>/，结构为
#     cov_<c>/class_mapping.json -> base/...            （符号链接）
#     cov_<c>/val  -> base/val                          （符号链接；void 类不在 val/test）
#     cov_<c>/test -> base/test                         （符号链接）
#     cov_<c>/train/<eval_class>/  -> base/train/<eval>  （符号链接整目录）
#     cov_<c>/train/<void_class>/  （真实目录，内含源图符号链接 + 过采样副本）
#   c=1.0 时选中全部 3,203 个 void 类、自然总数恰为 48,045、无需过采样，
#   整目录符号链接 base/train —— 相当于用链接复刻 base/train，可作为内部一致性
#   检查（该行的复评结果应≈表 3 G1 的 77.66%）。
#
# 调用：
#     python data/void_coverage_ablation.py \
#         --base-root ./data/obwx_processed \
#         --out-dir output/coverage_ablation/data \
#         --coverages 0.25,0.5,0.75,1.0
#
# 注：默认符号链接（零复制、省磁盘）；跨文件系统不支持时加 --link-mode copy。
#     --no-strict 仅用于离线小数据集逻辑冒烟测试，生产跑必须保持默认严格断言。
# ======================================================================
import argparse
import json
import os
import random
import shutil
import sys

IMG_EXTS = (".jpg", ".jpeg", ".png")

# 与 training/void_class.py 完全一致的口径（只读复用其判定逻辑，不 import 以减少耦合）
def load_full_mapping(processed_root):
    with open(os.path.join(processed_root, "class_mapping.json"), "r", encoding="utf-8") as f:
        return json.load(f)["class_to_idx"]


def _split_class_names(processed_root, split):
    p = os.path.join(processed_root, split)
    return {d for d in os.listdir(p) if os.path.isdir(os.path.join(p, d))}


def split_eval_void(processed_root, full_map):
    evaluable = _split_class_names(processed_root, "val") | _split_class_names(processed_root, "test")
    evaluable &= set(full_map)
    eval_names = sorted(evaluable)
    void_names = sorted(set(full_map) - set(eval_names))
    return eval_names, void_names


def count_images(class_dir):
    if not os.path.isdir(class_dir):
        return 0
    n = 0
    for fn in os.listdir(class_dir):
        if os.path.splitext(fn)[1].lower() in IMG_EXTS:
            n += 1
    return n


def make_link(src, dst, link_mode):
    """按 link_mode 建立链接；symlink 不支持时退化到 hardlink / copy。
    目录与文件都支持：copy 模式对目录用 copytree，对文件用 copy2。"""
    if os.path.isdir(src):
        if link_mode == "copy":
            shutil.copytree(src, dst)
            return
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copytree(src, dst)   # 无法建符号链接的目录退化为复制
        return
    # 文件
    if link_mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(src, dst)
    except OSError:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def _proportional_extras(natural, shortfall):
    """比例过采样 + 最大余数法，确保 Σ extras == shortfall。"""
    if shortfall <= 0:
        return {v: 0 for v in natural}
    total_nat = sum(natural.values())
    if total_nat == 0:  # 防御：选中类全空则均匀分配
        base = shortfall // len(natural)
        rem = shortfall - base * len(natural)
        extras = {v: base for v in natural}
        for i, v in enumerate(natural):
            if i < rem:
                extras[v] += 1
        return extras
    raw = {v: shortfall * natural[v] / total_nat for v in natural}
    floor = {v: int(raw[v]) for v in natural}
    rem = shortfall - sum(floor.values())
    frac_order = sorted(natural, key=lambda v: raw[v] - floor[v], reverse=True)
    for i in range(rem):
        floor[frac_order[i]] += 1
    return floor


def build_root(base_root, out_dir, coverage, link_mode, seed, force, strict):
    full = load_full_mapping(base_root)
    eval_names, void_names = split_eval_void(base_root, full)
    if strict:
        assert len(eval_names) == 3447, f"[strict] 可评测类数应为 3447，实际 {len(eval_names)}"
        assert len(void_names) == 3203, f"[strict] void 类数应为 3203，实际 {len(void_names)}"

    n_void = len(void_names)
    k = int(round(coverage * n_void))
    k = max(1, min(k, n_void))
    selected = void_names[:k]

    base_total = sum(count_images(os.path.join(base_root, "train", v)) for v in void_names)
    target_total = base_total  # 保持负样本总张数恒定

    natural = {v: count_images(os.path.join(base_root, "train", v)) for v in selected}
    natural_sum = sum(natural.values())
    shortfall = target_total - natural_sum
    assert shortfall >= 0, f"shortfall={shortfall} < 0：选中类自然总数已超过目标，逻辑异常"

    root = os.path.join(out_dir, f"cov_{coverage}")
    marker = os.path.join(root, ".built.json")
    if os.path.exists(root):
        if os.path.isfile(marker) and not force:
            print(f"⏭️  跳过已存在: {root}")
            return root
        shutil.rmtree(root)

    os.makedirs(root, exist_ok=True)
    make_link(os.path.join(base_root, "class_mapping.json"),
              os.path.join(root, "class_mapping.json"), link_mode)
    make_link(os.path.join(base_root, "val"), os.path.join(root, "val"), link_mode)
    make_link(os.path.join(base_root, "test"), os.path.join(root, "test"), link_mode)

    # ---- c=1.0（shortfall==0）：整目录符号链接 base/train，零复制复刻 ----
    if shortfall == 0:
        make_link(os.path.join(base_root, "train"), os.path.join(root, "train"), link_mode)
        summary = {
            "coverage": coverage, "n_selected_void": k, "n_void_total": n_void,
            "base_total_void": base_total, "natural_sum_selected": natural_sum,
            "target_total": target_total, "oversample_extra": 0,
            "seed": seed, "link_mode": link_mode, "whole_train_symlink": True,
        }
        with open(marker, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"✅ cov_{coverage}: 选中 {k}/{n_void} void 类（整目录链接 base/train，"
              f"自然总数={natural_sum}==目标，无需过采样）")
        return root

    # ---- 比例过采样 ----
    extras = _proportional_extras(natural, shortfall)
    targets = {v: natural[v] + extras[v] for v in selected}

    os.makedirs(os.path.join(root, "train"), exist_ok=True)

    # eval 类：整目录符号链接
    for e in eval_names:
        src = os.path.join(base_root, "train", e)
        if os.path.isdir(src):
            make_link(src, os.path.join(root, "train", e), link_mode)

    # 选中的 void 类：真实目录 + 源图链接 + 过采样副本
    rng = random.Random(seed)
    created_extra = 0
    for v in selected:
        src_dir = os.path.join(base_root, "train", v)
        dst_dir = os.path.join(root, "train", v)
        os.makedirs(dst_dir, exist_ok=True)
        imgs = [fn for fn in os.listdir(src_dir)
                if os.path.splitext(fn)[1].lower() in IMG_EXTS]
        for fn in imgs:
            make_link(os.path.join(src_dir, fn), os.path.join(dst_dir, fn), link_mode)
        need = targets[v] - len(imgs)
        for j in range(need):
            src_fn = rng.choice(imgs)
            stem, ext = os.path.splitext(src_fn)
            make_link(os.path.join(src_dir, src_fn),
                      os.path.join(dst_dir, f"{stem}_ov{j}{ext}"), link_mode)
            created_extra += 1

    summary = {
        "coverage": coverage, "n_selected_void": k, "n_void_total": n_void,
        "base_total_void": base_total, "natural_sum_selected": natural_sum,
        "target_total": target_total, "oversample_extra": created_extra,
        "seed": seed, "link_mode": link_mode, "whole_train_symlink": False,
    }
    with open(marker, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"✅ cov_{coverage}: 选中 {k}/{n_void} void 类 | 自然 {natural_sum} → 过采样至 "
          f"{target_total}（新增 {created_extra} 链接）")
    return root


def main():
    ap = argparse.ArgumentParser(description="负样本类别覆盖量梯度消融 · 数据预处理")
    ap.add_argument("--base-root", default="./data/obwx_processed",
                    help="基准已处理数据根（含 train/val/test/class_mapping.json）")
    ap.add_argument("--out-dir", default="output/coverage_ablation/data",
                    help="各 cov_<c>/ 数据根的父目录")
    ap.add_argument("--coverages", default="0.25,0.5,0.75,1.0",
                    help="逗号分隔的覆盖比例列表")
    ap.add_argument("--seed", type=int, default=0, help="过采样抽样的确定性种子")
    ap.add_argument("--link-mode", choices=["symlink", "copy"], default="symlink",
                    help="symlink=零复制（默认，需文件系统支持）；copy=真实复制（耗磁盘）")
    ap.add_argument("--force", action="store_true", help="重建已存在的数据根")
    ap.add_argument("--no-strict", action="store_true",
                    help="关闭 3447/3203/48045 严格断言（仅离线小数据冒烟测试用）")
    args = ap.parse_args()

    base_root = os.path.abspath(args.base_root)
    if not os.path.isdir(os.path.join(base_root, "train")):
        raise SystemExit(f"base-root 缺少 train/：{base_root}")
    os.makedirs(args.out_dir, exist_ok=True)

    covs = [float(x) for x in args.coverages.split(",") if x.strip()]
    for c in covs:
        build_root(base_root, args.out_dir, c, args.link_mode, args.seed,
                   args.force, not args.no_strict)


if __name__ == "__main__":
    main()
