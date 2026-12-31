# -*- coding: utf-8 -*-
"""
scripts/make_fig8.py
====================
论文图 8「定性可视化」的绘图脚本（**零训练成本**）。

三个子图的数据来源全部是**既有产物**，不需要任何新训练：

  (a) 可评测类测试样本特征的 t-SNE 分布（A 与 G1 两幅对照）
      —— 用两个既有 ckpt 各自编码测试集子集，取分类头前一层的 512 维特征
      （`probe_common.extract_features`，A 与 G 在该层维度一致，可直接对照）。
  (b) 混淆最严重字形对的混淆频次变化（A → G1）
      —— 由既有复评 JSON 的逐样本 `pred` / `labels` 构造混淆矩阵。
      ⚠️ 两个 JSON 的标签空间不同（A 是 full 6,650，G1 是 reordered 3,447），
      脚本内部建立 full → reordered 的映射后再比对，不做跨空间直接相减。
  (c) 以测试样本为查询的 top-k 近邻中 void 类的占比
      —— 直接读 `void_sim_v2_*.json` 的 T2 段（top-1/5/10/20 的 void 占比与 lift）。

隔离声明
--------
只读：加载既有 ckpt 编码特征、只读既有复评 JSON；**从不调用 `torch.save`**，
不写 `output/void_class_results/models/`，唯一产物是 `--out` 指定的 PNG。

⚠️ 图注纪律（与 §4.11 的**情形三**一致）
----------------------------------------
本图只度量「最易混淆类对上的错误频次是否下降」与「近邻中 void 类的占比」，
**不得**表述为「形近字间距被拉开」——§4.11 已判定该前提在 OBWX 上不成立。

用法
----
    CUDA_VISIBLE_DEVICES=0 python scripts/make_fig8.py \\
        --ckpt-a "<...>/10.24/best_maxvit_t_s0_base_.pth" \\
        --ckpt-g "<...>/10.24/best_maxvit_t_s3_sc05_.pth" \\
        --model maxvit_t --reval-dir "<...>/10.26/probe" \\
        --probe-json "<...>/10.26/probe/void_sim_v2_maxvit_t_s0_base.json" \\
        --out sci_figures_voidclass/fig8_qualitative.png

    # 本地冒烟（极少样本，仅验证脚本可跑通，图不可用于论文）
    python scripts/make_fig8.py --ckpt-a <a.pth> --ckpt-g <g.pth> \\
        --max-classes 4 --max-per-class 3 --out /tmp/fig8_smoke.png
"""
import os
import sys
import json
import argparse
import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_HERE, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.config import get_config                                    # noqa: E402
from probe_common import (build_eval_model, extract_features,          # noqa: E402
                          label_space, resolve_processed_root)
from reval_eval_head import _remap_legacy_classifier_keys              # noqa: E402
import training.run_v2 as rv                                           # noqa: E402

# 既有图 1–7、9 均用 okabe-ito 主题，此处沿用同一套色序
OKABE_ITO = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442",
             "#0072B2", "#D55E00", "#CC79A7"]


_CJK_PROBE_CHARS = "混淆频次字形对近邻占比基线本文删类随机顶之爲弔箕御"


def _font_covers_cjk(path):
    """直接查字形覆盖表，避免「字体装了但没有汉字」的假阳性。"""
    try:
        from matplotlib import ft2font
        f = ft2font.FT2Font(path)
        return all(f.get_char_index(ord(c)) > 0 for c in _CJK_PROBE_CHARS)
    except Exception:
        return False


def _setup_cjk(font_file=None):
    """按优先级找一块能画汉字的字体；全部失败则**硬报错**，绝不静默出豆腐块图。

    优先级：--font-file > 仓库内置 scripts/fonts/* > 系统已装字体族。
    """
    candidates = []   # (描述, 文件路径或 None, 字族名或 None)
    if font_file:
        candidates.append(("--font-file", font_file, None))
    bundled = os.path.join(_HERE, "fonts")
    if os.path.isdir(bundled):
        for fn in sorted(os.listdir(bundled)):
            if fn.lower().endswith((".ttf", ".otf", ".ttc")):
                candidates.append((f"bundled:{fn}", os.path.join(bundled, fn), None))
    for fam in ["Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC",
                "Source Han Sans SC", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
                "AR PL UMing CN", "Droid Sans Fallback", "PingFang SC",
                "Arial Unicode MS"]:
        candidates.append((f"system:{fam}", None, fam))

    for desc, path, fam in candidates:
        try:
            if path is not None:
                if not os.path.isfile(path) or not _font_covers_cjk(path):
                    continue
                matplotlib.font_manager.fontManager.addfont(path)
                name = matplotlib.font_manager.FontProperties(fname=path).get_name()
                plt.rcParams["font.sans-serif"] = [name]
            else:
                matplotlib.font_manager.findfont(fam, fallback_to_default=False)
                plt.rcParams["font.sans-serif"] = [fam]
            plt.rcParams["axes.unicode_minus"] = False
            print(f"中文字体: {desc} -> {plt.rcParams['font.sans-serif'][0]}")
            return plt.rcParams["font.sans-serif"][0]
        except Exception:
            continue

    raise RuntimeError(
        "❌ 未找到任何可渲染汉字的字体，图 8 将全部显示为「□」（本次报错，不产出废图）。\n"
        "   修法（任选其一）：\n"
        "   1) 把任意一个 CJK 字体文件放进 scripts/fonts/（如 SimHei.ttf 或\n"
        "      NotoSansCJKsc-Regular.otf），随仓库同步到本机后重跑；\n"
        "   2) 传 --font-file /path/to/some_cjk_font.ttf；\n"
        "   3) Linux 上 sudo apt install fonts-noto-cjk 后重跑。")


class PathDataset(torch.utils.data.Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, ci = self.items[i]
        from PIL import Image
        return self.tf(image=np.array(Image.open(path).convert("RGB")))["image"], ci


@torch.no_grad()
def encode(model, items, tf, device, batch_size=32):
    dl = DataLoader(PathDataset(items, tf), batch_size=batch_size, shuffle=False,
                    num_workers=0)
    feats, labels = [], []
    for x, y in dl:
        feats.append(extract_features(model, x.to(device)).float().cpu())
        labels.append(y)
    if not feats:
        return torch.zeros(0, 1), torch.zeros(0, dtype=torch.long)
    return torch.cat(feats), torch.cat(labels)


def load_model(ckpt, model_key, n_classes, scheme, device):
    """复用 reval_eval_head 的装载逻辑（含 legacy 键名重映射与硬门）。"""
    model = build_eval_model(model_key, n_classes, scheme=scheme,
                             supcon_pos="view",
                             supcon_void_neg=1 if scheme == 3 else 0).to(device)
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and ("state_dict" in raw or "model_state_dict" in raw):
        raw = raw.get("model_state_dict") or raw.get("state_dict")
    sd, n_remap = _remap_legacy_classifier_keys(raw)
    if n_remap:
        print(f"  [legacy-ckpt] {os.path.basename(ckpt)}: 重映射 {n_remap} 个分类头键")
    keys = set(model.state_dict().keys())
    res = model.load_state_dict({k: v for k, v in sd.items() if k in keys}, strict=False)
    head_missing = [k for k in res.missing_keys
                    if ".classifier.head." in k or ".classifier.pre." in k
                    or k.startswith("classifier.")]
    if head_missing:
        raise RuntimeError(f"❌ {ckpt} 分类头未装载成功（{len(head_missing)} 键 missing）")
    model.eval()
    return model


def build_full_to_reordered(root, eval_names):
    """full 空间索引 → reordered 空间索引（仅可评测类；void 类返回 -1）。"""
    c2i_full = json.load(open(os.path.join(root, "class_mapping.json"),
                              encoding="utf-8"))["class_to_idx"]
    _, _, eval_names_sorted, _ = label_space(root, "reordered")
    c2i_re = {n: i for i, n in enumerate(eval_names_sorted)}
    return {c2i_full[n]: c2i_re.get(n, -1) for n in eval_names if n in c2i_full}


def confusion_from_arrays(labels, preds, n_cls):
    m = (labels >= 0) & (preds >= 0) & (labels < n_cls) & (preds < n_cls)
    lab, prd = labels[m], preds[m]
    idx = lab.numpy().astype(np.int64) * n_cls + prd.numpy().astype(np.int64)
    cm = np.bincount(idx, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    return cm


def parse_args():
    ap = argparse.ArgumentParser(description="图 8 定性可视化（零训练）")
    ap.add_argument("--ckpt-a", required=True, help="A 行权重（scheme 0，6,650 维头）")
    ap.add_argument("--ckpt-g", required=True, help="G1 行权重（scheme 3，3,447 维头）")
    ap.add_argument("--model", choices=["fusion", "maxvit_t"], default="maxvit_t")
    ap.add_argument("--reval-dir", default=os.path.join(
        _ROOT, "output", "void_class_results", "probe"))
    ap.add_argument("--a-json", default=None, help="默认 <reval-dir>/closed_set_reval_<model>_s0_base_tta1.json")
    ap.add_argument("--g-json", default=None, help="默认 <reval-dir>/evalhead_<model>_s3_sc05.json")
    ap.add_argument("--probe-json", default=None, help="void_sim_v2_*.json（T2 段）")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-classes", type=int, default=30, help="t-SNE 取多少个类")
    ap.add_argument("--max-per-class", type=int, default=20, help="每类取多少张")
    ap.add_argument("--top-k", type=int, default=25, help="混淆类对数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(
        _ROOT, "sci_figures_voidclass", "fig8_qualitative.png"))
    ap.add_argument("--font-file", default=None,
                    help="手动指定 CJK 字体文件（.ttf/.otf/.ttc）；"
                         "缺省依次尝试 scripts/fonts/ 内置字体与系统已装字体，"
                         "全部失败则报错退出，不产出豆腐块图")
    return ap.parse_args()


def main():
    args = parse_args()
    _setup_cjk(args.font_file)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = get_config()
    root = resolve_processed_root(cfg, args.data_root)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"数据根: {root}\n设备: {device}")

    _, info_re, eval_names, void_names = label_space(root, "reordered")
    n_eval = info_re["n_eval"]

    # ---------------- (a) t-SNE ----------------
    _, eval_tf = rv._transforms(cfg, args.img_size)
    ds = datasets.ImageFolder(os.path.join(root, "test"))
    by_class = {}
    for path, fi in ds.samples:
        by_class.setdefault(ds.classes[fi], []).append(path)
    c2i_re = {n: i for i, n in enumerate(eval_names)}
    picked = sorted([c for c in by_class if c in c2i_re],
                    key=lambda c: -len(by_class[c]))[:args.max_classes]
    items = []
    for c in picked:
        for p in sorted(by_class[c])[:args.max_per_class]:
            items.append((p, c2i_re[c]))
    print(f"t-SNE 子集: {len(picked)} 类 / {len(items)} 张")

    model_a = load_model(args.ckpt_a, args.model, info_re["n_total"], 0, device)
    model_g = load_model(args.ckpt_g, args.model, n_eval, 3, device)
    fa, ya = encode(model_a, items, eval_tf, device, args.batch_size)
    fg, yg = encode(model_g, items, eval_tf, device, args.batch_size)
    print(f"特征维度: A={tuple(fa.shape)}  G={tuple(fg.shape)}")
    if fa.shape[1] != fg.shape[1]:
        print(f"⚠️ 两侧特征维度不同（{fa.shape[1]} vs {fg.shape[1]}），"
              "t-SNE 仍分别降维，但不可直接比较坐标")

    from sklearn.manifold import TSNE
    n = fa.shape[0]
    perp = max(5, min(30, max(2, n // 10)))
    za = TSNE(n_components=2, perplexity=perp, init="pca",
              random_state=args.seed).fit_transform(fa.numpy())
    zg = TSNE(n_components=2, perplexity=perp, init="pca",
              random_state=args.seed).fit_transform(fg.numpy())

    # ---------------- (b) 混淆类对 ----------------
    a_json = args.a_json or os.path.join(
        args.reval_dir, f"closed_set_reval_{args.model}_s0_base_tta1.json")
    g_json = args.g_json or os.path.join(
        args.reval_dir, f"evalhead_{args.model}_s3_sc05.json")
    pair_info = None
    if os.path.exists(a_json) and os.path.exists(g_json):
        ja = json.load(open(a_json, encoding="utf-8"))
        jg = json.load(open(g_json, encoding="utf-8"))
        f2r = build_full_to_reordered(root, eval_names)
        lut = np.full(max(f2r.keys()) + 1, -1, dtype=np.int64)
        for k, v in f2r.items():
            lut[k] = v
        la = torch.tensor(ja["labels"], dtype=torch.long)
        pa = torch.tensor(ja["pred_closed"], dtype=torch.long)
        la_r = torch.tensor(lut[la.numpy()], dtype=torch.long)
        pa_r = torch.tensor(np.where(pa.numpy() < len(lut), lut[np.clip(pa.numpy(), 0, len(lut) - 1)], -1),
                            dtype=torch.long)
        lg = torch.tensor(jg["labels"], dtype=torch.long)
        pg = torch.tensor(jg["pred"], dtype=torch.long)
        cm_a = confusion_from_arrays(la_r, pa_r, n_eval)
        cm_g = confusion_from_arrays(lg, pg, n_eval)
        off_a = cm_a - np.diag(np.diag(cm_a))
        idx = np.dstack(np.unravel_index(np.argsort(off_a.ravel())[::-1],
                                         off_a.shape))[0]
        pairs = [(int(i), int(j)) for i, j in idx if i != j][:args.top_k]
        pair_info = {
            "pairs": pairs, "cm_a": cm_a, "cm_g": cm_g,
            "err_a": float(off_a.sum()), "err_g": float((cm_g - np.diag(np.diag(cm_g))).sum()),
        }
        print(f"混淆矩阵: A 非对角合计 {pair_info['err_a']:.0f} | "
              f"G1 非对角合计 {pair_info['err_g']:.0f}")
    else:
        print(f"⚠️ 未找到复评 JSON（{a_json} / {g_json}），跳过子图 (b)")

    # ---------------- (c) top-k 近邻 void 占比 ----------------
    t2 = None
    pj = args.probe_json or os.path.join(
        args.reval_dir, f"void_sim_v2_{args.model}_s0_base.json")
    if os.path.exists(pj):
        jp = json.load(open(pj, encoding="utf-8"))
        # 探针 JSON 的实际键是 T2_single_original_gallery（原始图参考库口径）
        t2 = jp.get("T2") or jp.get("T2_single_original_gallery")
        if t2 is None:
            print(f"⚠️ {pj} 中未找到 T2 段（顶层键 {list(jp.keys())}），跳过子图 (c)")
        else:
            print(f"T2 段已读取: {pj}")
    else:
        print(f"⚠️ 未找到探针 JSON（{pj}），跳过子图 (c)")

    # ---------------- 绘图 ----------------
    fig = plt.figure(figsize=(15.5, 9.2))
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.0, 0.92],
                           hspace=0.32, wspace=0.26)
    ncol = len(OKABE_ITO)
    colors = np.array([OKABE_ITO[i % ncol] for i in range(len(picked))])

    for k, (z, y, title) in enumerate([
            (za, ya, "(a1) A：开放集 CE 基线"),
            (zg, yg, "(a2) G1：本文方法")]):
        ax = fig.add_subplot(gs[0, k])
        for ci, cname in enumerate(picked):
            m = (y.numpy() == c2i_re[cname])
            ax.scatter(z[m, 0], z[m, 1], s=12, alpha=0.75,
                       color=OKABE_ITO[ci % ncol])
        # 类数多时逐个标注会溢出画布，改为只标出 8 个最多样本的类
        for ci, cname in enumerate(picked[:8]):
            m = (y.numpy() == c2i_re[cname])
            if m.any():
                ax.annotate(cname, xy=(z[m, 0].mean(), z[m, 1].mean()),
                            fontsize=7.5, color=OKABE_ITO[ci % ncol],
                            fontweight="bold")
        ax.set_title(f"{title}（每色一类，共 {len(picked)} 类）", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("t-SNE 1", fontsize=9)
        ax.set_ylabel("t-SNE 2", fontsize=9)

    ax_c = fig.add_subplot(gs[0, 2])
    if t2 is not None:
        frac_map = t2.get("topk_void_fraction", {})
        lift_map = t2.get("lift", {})
        ks = sorted(int(k) for k in frac_map) or [1, 5, 10, 20]
        ks_label = [f"top-{k}" for k in ks]
        frac = [100.0 * float(frac_map[str(k)]) for k in ks]
        base = 100.0 * float(t2.get("random_baseline", 0))
        lift = [float(lift_map.get(str(k), 0.0)) for k in ks]
        x = np.arange(len(ks))
        ax_c.bar(x - 0.2, frac, width=0.4, color=OKABE_ITO[2], label="实测 void 占比")
        ax_c.bar(x + 0.2, [base] * len(ks), width=0.4, color=OKABE_ITO[0],
                 label="随机基线")
        for i, (f_, l_) in enumerate(zip(frac, lift)):
            ax_c.text(i - 0.2, f_ + 1.0, f"{f_:.1f}%\nlift {l_:.2f}",
                      ha="center", fontsize=7.5)
        ax_c.set_xticks(x)
        ax_c.set_xticklabels(ks_label, fontsize=9)
        ax_c.set_ylabel("近邻中 void 类占比 (%)", fontsize=9)
        ax_c.set_title("(c) top-k 近邻中的 void 类占比", fontsize=11)
        ax_c.legend(fontsize=8)
        ax_c.set_ylim(0, max(max(frac), base) * 1.35 + 5)
    else:
        ax_c.text(0.5, 0.5, "（缺 void_sim_v2 JSON）", ha="center", va="center")
        ax_c.set_title("(c) top-k 近邻中的 void 类占比", fontsize=11)

    ax_b = fig.add_subplot(gs[1, :])
    if pair_info is not None:
        pairs = pair_info["pairs"]
        va = [pair_info["cm_a"][i, j] for i, j in pairs]
        vg = [pair_info["cm_g"][i, j] for i, j in pairs]
        x = np.arange(len(pairs))
        ax_b.bar(x - 0.2, va, width=0.4, color=OKABE_ITO[6], label="A：基线混淆频次")
        ax_b.bar(x + 0.2, vg, width=0.4, color=OKABE_ITO[3], label="G1：本文混淆频次")
        # 用字形名而非数字索引标注，便于读者直接读出「哪个字被认成哪个字」
        def _nm(i):
            return eval_names[i] if 0 <= i < len(eval_names) else str(i)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels([f"{_nm(i)}→{_nm(j)}" for i, j in pairs],
                             rotation=90, fontsize=8)
        ax_b.set_ylabel("混淆样本数", fontsize=9)
        ax_b.set_title(
            f"(b) 最易混淆的 {len(pairs)} 个类对上的混淆频次变化"
            f"（非对角合计：A {pair_info['err_a']:.0f} → G1 {pair_info['err_g']:.0f}）",
            fontsize=11)
        ax_b.legend(fontsize=9)
    else:
        ax_b.text(0.5, 0.5, "（缺复评 JSON）", ha="center", va="center")
        ax_b.set_title("(b) 最易混淆类对的混淆频次变化", fontsize=11)

    fig.suptitle("图 8　定性可视化：(a) 特征空间 t-SNE；(b) 混淆频次变化；(c) 近邻 void 占比",
                 fontsize=12.5, y=0.985)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"✅ 已写出 {args.out}")
    meta = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "ckpt_a": args.ckpt_a, "ckpt_g": args.ckpt_g,
            "tsne_classes": picked, "tsne_samples": len(items),
            "perplexity": perp}
    if pair_info is not None:
        meta["confusion"] = {"top_pairs": pair_info["pairs"],
                             "offdiag_a": pair_info["err_a"],
                             "offdiag_g": pair_info["err_g"]}
    mp = os.path.splitext(args.out)[0] + "_meta.json"
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"✅ 已写出 {mp}")


if __name__ == "__main__":
    main()
