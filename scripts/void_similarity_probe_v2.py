"""
scripts/void_similarity_probe_v2.py
===================================
仅训练类（void class）形近性前提检验 —— 第二版（混淆受控版）。

⚠️ 本脚本只做**只读**的事：不写任何训练产物，不改动 training/ 与 models/ 下的
任何模型或训练代码。它复用 scripts/probe_common.py 的模型构造与特征提取路径，
额外新增的能力（区分「原始图」与「增广图」）通过读取磁盘文件名顺序实现，
不依赖对 data/preprocess.py 的任何修改。

--------------------------------------------------------------------------
为什么要写第二版
--------------------------------------------------------------------------
第一版（void_similarity_probe.py）只报告「top-k 近邻中 void 类占比 vs 随机基线」。
该指标存在一个足以推翻结论的混淆，以及一个此前未被发现的结构性事实：

【事实 F1】void 类身份是原始样本数的确定性函数。
    data/preprocess.py:443 硬编码 `if original_count <= 3: 全部进 train`。
    实测：V 类 original ∈ {1,2,3}；E 类 original ≥ 4；二者**完全分离、零重叠**。
    规则 `original <= 3` 预测出的 3203 个 void 类与真实 void 集合**逐一相符**。
    ⇒ 不存在任何「original ≥ 4 的 void 类」或「original ≤ 3 的可评测类」，
      因此**按原始样本数做 1:1 匹配在数学上不可行（无共同支撑域）**。

【混淆 C-A】增广冗余抬高近邻命中率。
    V 类的 15 张训练图由 1–3 张原图增广而来（preprocess.py:376-406 先原图后增广），
    类内高度自相似 → 在特征空间形成密集小簇 → top-k 检索时「一进全进」，
    人为抬高 void 类的近邻占比。这与「形近」是两回事。

【混淆 C-B】形近性与少样本效应不可识别。
    由于 F1，任何 V/E 之间的形近性差异都无法与「原始样本数」的效应分离。

--------------------------------------------------------------------------
本脚本的四路检验
--------------------------------------------------------------------------
T1  增广参考库（每类前 4 张，含增广）      —— 复现第一版协议，但**已知受 C-A 污染**，
                                              仅作为对照基线报告，不作为判据。
T2  等数原图参考库（每类恰好 1 张原始图）   —— 每类在参考库中只占 1 个点，
                                              簇内冗余（C-A）与图像数不平衡同时消除。
                                              随机基线 = |V|/|S| = 3203/6650 = 48.17%。
T3  回归断点（RDD）分档趋势                 —— 按 original 分档
                                              [1][2][3] | [4-5][6-8][9-15][16+]，
                                              观察形近性指标在 original=3→4 断点处
                                              是否**跳跃**。连续过渡 ⇒ 形近性只是
                                              样本稀疏度的平滑函数，V 类并不特殊。
T4  类质心拥挤度（centroid crowding）       —— 类级别指标，对「每类参考图张数」
                                              不敏感，直接度量某类在特征空间中是否
                                              位于密集区（即是否形近）。

判读规则（与论文 §4.11 一致）
    · T2 lift > 1 且 T3 在断点处跳跃  → 支持「V 类确为形近难负样本」
    · T2 lift > 1 但 T3 连续过渡      → 形近性是样本稀疏度的副产品，C2 须重新表述
    · T2 lift ≈ 1                     → C2 降级为「扩大负样本的类别覆盖」

用法
----
    # 真实运行（需要 ckpt）
    python scripts/void_similarity_probe_v2.py --ckpt path/to/best.pth --tag baseline

    # 冒烟测试（无 ckpt，随机权重，只跑前 200 类）
    python scripts/void_similarity_probe_v2.py --no-ckpt --limit-classes 200 --max-ref 4
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.probe_common import (build_eval_model, load_ckpt,      # noqa: E402
                                  project_features, resolve_processed_root)
from utils.config import get_config                                  # noqa: E402


# ----------------------------------------------------------------------
# 数据侧：只读磁盘，区分「原始图」与「增广图」
# ----------------------------------------------------------------------
def load_class_stats(root):
    """读 preprocess_stats.json，返回 {类名: dict(original, val, test, n_orig_train, is_void)}。"""
    path = os.path.join(root, "preprocess_stats.json")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    for name, v in d["class_stats"].items():
        val = int(v.get("val_success", 0))
        test = int(v.get("test_success", 0))
        orig = int(v.get("original", 0))
        # train 划分中的**原始图**张数 = 原图总数 - val - test
        # （val/test 直接取自原图，train 内前 n_orig_train 张为原图，其余为增广补齐）
        n_orig_train = max(0, orig - val - test)
        out[name] = dict(original=orig, val=val, test=test,
                         n_orig_train=n_orig_train,
                         is_void=(val + test == 0))
    return out


def img_transform(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def build_reference_index(root, class_names, max_ref):
    """
    按类名分组收集 train 目录下的前 max_ref 张图。
    返回 list of (class_index, local_index, path)。
    依赖：ImageFolder 对每个类内文件按文件名字典序排列，
          而预处理保存为 0000.jpg, 0001.jpg, ... 故字典序 == 保存顺序，
          即：前 n_orig_train 张为原始图，其后为增广图。
    """
    ds = datasets.ImageFolder(os.path.join(root, "train"))
    name_to_folder_idx = {n: i for i, n in enumerate(ds.classes)}
    per_class = defaultdict(list)
    for path, folder_idx in ds.samples:
        cls_name = ds.classes[folder_idx]
        per_class[cls_name].append(path)

    items = []
    for ci, cls_name in enumerate(class_names):
        if cls_name not in name_to_folder_idx:
            continue
        paths = sorted(per_class.get(cls_name, []))[:max_ref]
        for li, p in enumerate(paths):
            items.append((ci, li, p))
    return items


class PathListDataset(torch.utils.data.Dataset):
    """注意：不要在实例上挂模块对象（Windows spawn 下无法 pickle）。"""

    def __init__(self, items, tf):
        self.items = items
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ci, li, p = self.items[i]
        img = Image.open(p).convert("RGB")
        return self.tf(img), ci, li


@torch.no_grad()
def encode_paths(model, items, tf, device, batch_size, desc="encode"):
    ds = PathListDataset(items, tf)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=2, pin_memory=False)
    feats, cis, lis = [], [], []
    for x, ci, li in dl:
        x = x.to(device, non_blocking=True)
        f = project_features(model, x)
        feats.append(f.cpu())
        cis.append(ci)
        lis.append(li)
    return (torch.cat(feats) if feats else torch.zeros(0, 1)), \
           torch.cat(cis) if cis else torch.zeros(0, dtype=torch.long), \
           torch.cat(lis) if lis else torch.zeros(0, dtype=torch.long)


def build_query_items(root, class_names, max_query, seed=42):
    ds = datasets.ImageFolder(os.path.join(root, "test"))
    folder_to_name = {i: n for i, n in enumerate(ds.classes)}
    name_to_ci = {n: i for i, n in enumerate(class_names)}
    per_class = defaultdict(list)
    for path, folder_idx in ds.samples:
        per_class[folder_to_name[folder_idx]].append(path)
    items = []
    for cls_name, paths in per_class.items():
        if cls_name not in name_to_ci:
            continue
        for p in sorted(paths):
            items.append((name_to_ci[cls_name], 0, p))
    if max_query and len(items) > max_query:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(items), generator=g)[:max_query].tolist()
        items = [items[i] for i in idx]
    return items


# ----------------------------------------------------------------------
# 检验主体
# ----------------------------------------------------------------------
def topk_void_fraction(q_feat, q_lab, ref_feat, ref_lab, void_mask_ref, topks):
    """逐查询在**排除自身类别**的参考库中取 top-k，统计 void 图像占比。"""
    K = max(topks)
    out = {k: {"void": 0, "total": 0} for k in topks}
    CH = 512
    for s in range(0, q_feat.size(0), CH):
        q = q_feat[s:s + CH].to(ref_feat.device)
        ql = q_lab[s:s + CH].to(ref_feat.device)
        sim = q @ ref_feat.t()                                  # (B, R)
        sim = sim.masked_fill(ref_lab.unsqueeze(0) == ql.unsqueeze(1), -1e9)
        _, idx = torch.topk(sim, k=min(K, ref_feat.size(0)), dim=1)
        isv = void_mask_ref[idx]
        for k in topks:
            kk = min(k, idx.size(1))
            out[k]["void"] += int(isv[:, :kk].sum())
            out[k]["total"] += int(isv[:, :kk].numel())
    return {k: (v["void"] / v["total"] if v["total"] else float("nan"))
            for k, v in out.items()}


def centroid_crowding(ref_feat, ref_lab, n_classes, k_nn=10, chunk=1024):
    """
    每类质心（L2 归一化后取平均再归一）到最近 k_nn 个**其他类**质心的平均余弦。
    值越高 = 该类在特征空间中越拥挤 = 越形近。
    """
    D = ref_feat.size(1)
    sums = torch.zeros(n_classes, D)
    cnt = torch.zeros(n_classes)
    sums.index_add_(0, ref_lab, ref_feat)
    cnt.index_add_(0, ref_lab, torch.ones_like(ref_feat[:, 0]))
    cnt = cnt.clamp(min=1)
    cent = F.normalize(sums / cnt.unsqueeze(1), dim=1)

    res = torch.zeros(n_classes)
    for s in range(0, n_classes, chunk):
        c = cent[s:s + chunk]
        sim = c @ cent.t()                                      # (B, N)
        sim.scatter_(1, torch.arange(s, s + c.size(0)).unsqueeze(1), -1e9)
        kk = min(k_nn, n_classes - 1)
        top = torch.topk(sim, k=kk, dim=1).values
        res[s:s + c.size(0)] = top.mean(dim=1).cpu()
    return res


def rdd_table(crowd, stats_list, bins):
    """按 original 分档汇总拥挤度。bins: list of (label, lo, hi)。"""
    rows = []
    for label, lo, hi in bins:
        idx = [i for i, st in enumerate(stats_list) if lo <= st["original"] <= hi]
        if not idx:
            rows.append(dict(bin=label, n_classes=0, original_range=[lo, hi],
                             crowd_mean=None, crowd_std=None,
                             avg_n_orig_train=None, is_void_side=hi <= 3))
            continue
        vals = torch.tensor([crowd[i].item() for i in idx])
        avg_n = sum(stats_list[i]["n_orig_train"] for i in idx) / len(idx)
        rows.append(dict(bin=label, n_classes=len(idx), original_range=[lo, hi],
                         crowd_mean=float(vals.mean()),
                         crowd_std=float(vals.std()) if len(idx) > 1 else 0.0,
                         avg_n_orig_train=round(avg_n, 2),
                         is_void_side=hi <= 3))
    return rows


# ----------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--no-ckpt", action="store_true",
                    help="不加载权重（仅用于通路冒烟测试）")
    ap.add_argument("--model", choices=["fusion", "maxvit_t"], default="maxvit_t")
    ap.add_argument("--scheme", type=int, default=0)
    ap.add_argument("--tag", default="probe_v2")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-ref", type=int, default=8,
                    help="每类最多编码多少张 train 图（含原图与增广）")
    ap.add_argument("--max-query", type=int, default=3000)
    ap.add_argument("--limit-classes", type=int, default=0,
                    help=">0 时只取前 N 个类（冒烟测试）")
    ap.add_argument("--topk", default="1,5,10,20")
    ap.add_argument("--knn", type=int, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_config()
    root = resolve_processed_root(cfg, args.data_root)
    img_size = args.img_size or int(cfg["data"].get("image_size", 224))

    # ---- 类别空间 ----
    all_stats = load_class_stats(root)
    class_names = sorted(all_stats.keys())
    if args.limit_classes and args.limit_classes > 0:
        class_names = class_names[:args.limit_classes]
    n_classes = len(class_names)
    stats_list = [all_stats[n] for n in class_names]
    void_flag = torch.tensor([1 if st["is_void"] else 0 for st in stats_list])
    n_orig_train = [st["n_orig_train"] for st in stats_list]

    # ---- 模型 ----
    model = build_eval_model(args.model, n_classes, scheme=args.scheme)
    model.to(device).eval()
    ckpt_info = None
    if args.ckpt and not args.no_ckpt:
        missing, unexpected = load_ckpt(model, args.ckpt, device)
        ckpt_info = {"path": args.ckpt,
                     "n_missing": len(missing), "n_unexpected": len(unexpected)}
        print(f"[ckpt] loaded, missing={len(missing)} unexpected={len(unexpected)}")
    else:
        print("[ckpt] 未加载权重 —— 结果仅用于通路验证，不可用于论文")

    tf = img_transform(img_size)

    # ---- 一次性编码每类前 max_ref 张 ----
    ref_items = build_reference_index(root, class_names, args.max_ref)
    print(f"[ref] 参考图库 {len(ref_items)} 张 / {n_classes} 类 (max_ref={args.max_ref})")
    ref_feat, ref_ci, ref_li = encode_paths(model, ref_items, tf, device,
                                            args.batch_size, "ref")
    ref_feat = F.normalize(ref_feat, dim=1)
    # 每张参考图是否为「原始图」
    n_orig_vec = torch.tensor(n_orig_train, dtype=torch.long)
    ref_is_orig = ref_li < n_orig_vec[ref_ci]
    ref_is_void = void_flag[ref_ci].bool()

    # ---- 查询集 ----
    q_items = build_query_items(root, class_names, args.max_query)
    print(f"[query] 测试集查询 {len(q_items)} 张")
    q_feat, q_ci, _ = encode_paths(model, q_items, tf, device, args.batch_size, "query")
    q_feat = F.normalize(q_feat, dim=1)

    topks = [int(t) for t in args.topk.split(",") if t.strip()]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        # 五个张量必须整体同设备：任何漏搬都会在后续布尔掩码运算时报
        # "Expected all tensors to be on the same device"（2026-10-26 实测踩坑）。
        ref_feat, ref_ci, ref_li = ref_feat.cuda(), ref_ci.cuda(), ref_li.cuda()
        ref_is_void, ref_is_orig = ref_is_void.cuda(), ref_is_orig.cuda()

    result = {"tag": args.tag, "n_classes": n_classes,
              "n_void": int(void_flag.sum()), "ckpt": ckpt_info,
              "max_ref": args.max_ref, "n_queries": len(q_items)}

    # ---------- T1 增广参考库（每类前 4 张，含增广）----------
    sel = (ref_li < 4)
    t1 = topk_void_fraction(q_feat, q_ci, ref_feat[sel], ref_ci[sel],
                            ref_is_void[sel], topks)
    base1 = float(ref_is_void[sel].float().mean())
    result["T1_augmented_gallery"] = {
        "n_ref": int(sel.sum()), "random_baseline": base1,
        "topk_void_fraction": t1,
        "lift": {k: (t1[k] / base1 if base1 > 0 else None) for k in t1}}

    # ---------- T2 等数原图参考库（每类恰好 1 张原始图）----------
    sel2 = ref_is_orig & (ref_li == 0)
    t2 = topk_void_fraction(q_feat, q_ci, ref_feat[sel2], ref_ci[sel2],
                            ref_is_void[sel2], topks)
    base2 = float(ref_is_void[sel2].float().mean())
    result["T2_single_original_gallery"] = {
        "n_ref": int(sel2.sum()), "random_baseline": base2,
        "topk_void_fraction": t2,
        "lift": {k: (t2[k] / base2 if base2 > 0 else None) for k in t2}}

    # ---------- T4 类质心拥挤度（仅用原始图）----------
    sel4 = ref_is_orig
    crowd = centroid_crowding(ref_feat[sel4].cpu(), ref_ci[sel4].cpu(),
                              n_classes, k_nn=args.knn)
    v_mask = void_flag.bool()
    result["T4_centroid_crowding"] = {
        "k_nn": args.knn,
        "void_mean": float(crowd[v_mask].mean()) if int(v_mask.sum()) else None,
        "void_std": float(crowd[v_mask].std()) if int(v_mask.sum()) > 1 else 0.0,
        "eval_mean": float(crowd[~v_mask].mean()) if int((~v_mask).sum()) else None,
        "eval_std": float(crowd[~v_mask].std()) if int((~v_mask).sum()) > 1 else 0.0,
        "gap_void_minus_eval": float(crowd[v_mask].mean() - crowd[~v_mask].mean())
        if int(v_mask.sum()) and int((~v_mask).sum()) else None}

    # ---------- T3 RDD 分档 ----------
    bins = [("orig=1", 1, 1), ("orig=2", 2, 2), ("orig=3", 3, 3),
            ("orig=4-5", 4, 5), ("orig=6-8", 6, 8), ("orig=9-15", 9, 15),
            ("orig>=16", 16, 10 ** 6)]
    result["T3_rdd_bins"] = rdd_table(crowd, stats_list, bins)

    # ---------- 结构性事实 F1 ----------
    v_orig = [st["original"] for st in stats_list if st["is_void"]]
    e_orig = [st["original"] for st in stats_list if not st["is_void"]]
    result["F1_deterministic_rule"] = {
        "rule": "original <= 3  <=>  void class",
        "void_original_max": max(v_orig) if v_orig else None,
        "eval_original_min": min(e_orig) if e_orig else None,
        "overlap": bool(set(v_orig) & set(e_orig)),
        "rule_predicts_exactly": (max(v_orig) <= 3 and (not e_orig or min(e_orig) >= 4))
        if v_orig else False}

    # ---------- 输出 ----------
    out = args.out or os.path.join(_ROOT, "output", "probe",
                                   f"void_sim_v2_{args.tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 68)
    print("F1  void 类身份 = 原始样本数 <= 3 的确定性规则"
          f"   V 侧 max={result['F1_deterministic_rule']['void_original_max']}, "
          f"E 侧 min={result['F1_deterministic_rule']['eval_original_min']}, "
          f"重叠={result['F1_deterministic_rule']['overlap']}")
    print("=" * 68)
    for key, title in [("T1_augmented_gallery", "T1 增广参考库（受增广冗余污染）"),
                       ("T2_single_original_gallery",
                        "T2 等数原图参考库（混淆受控，主判据）")]:
        r = result[key]
        print(f"\n{title}  参考图 {r['n_ref']} 张，随机基线 {100*r['random_baseline']:.2f}%")
        for k in topks:
            v = r["topk_void_fraction"][k] * 100
            lf = r["lift"][k]
            print(f"   top-{k:<3} void 占比 {v:6.2f}%   lift = {lf:.3f}")
    t4 = result["T4_centroid_crowding"]
    print(f"\nT4 类质心拥挤度 (k={args.knn})")
    print(f"   void  {t4['void_mean']:.4f} ± {t4['void_std']:.4f}")
    print(f"   eval  {t4['eval_mean']:.4f} ± {t4['eval_std']:.4f}")
    print(f"   gap   {t4['gap_void_minus_eval']:+.4f}")
    print("\nT3 RDD 分档（在 original=3→4 断点处是否跳跃）")
    print(f"   {'档位':<12}{'类数':>7}{'拥挤度均值':>12}{'标准差':>10}{'平均原图数':>11}")
    for r in result["T3_rdd_bins"]:
        if r["n_classes"] == 0:
            continue
        mark = " ←V侧" if r["is_void_side"] else ""
        print(f"   {r['bin']:<12}{r['n_classes']:>7}{r['crowd_mean']:>12.4f}"
              f"{r['crowd_std']:>10.4f}{r['avg_n_orig_train']:>11.2f}{mark}")
    print(f"\n结果已写入: {out}")


if __name__ == "__main__":
    main()
