#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
paired_mcnemar.py —— 配对检验与分层增益（论文 §4.7 表 6、§4.10 表 9 的取数脚本）

用途
----
把两份「逐样本预测」结果在同一测试集上做配对比较，输出：
  1. 对齐后的同口径闭集准确率（各配置）；
  2. McNemar 精确二项检验（n01 / n10 / p），并给出 Holm–Bonferroni 校正后的判定；
  3. 逐类正确样本数的变化（提升 / 下降 / 持平类数）；
  4. 按每类训练样本数分层的准确率与增益（§4.7 表 6）。

为什么需要对齐
--------------
`reval_closed_set.py` 在 **full** 标签空间（6,650 类）上评测，`reval_eval_head.py`
在 **reordered** 标签空间（3,447 类）上评测，二者的类别下标不同。但两个 loader
的样本顺序一致，因此可以由「同一样本位置的真值下标」反推出一个位置级双射，
把前者的预测映射进后者的空间，再做逐样本配对。本脚本会**校验该映射是零冲突双射**，
校验不通过则拒绝配对（避免产生虚假的显著性）。

用法
----
python scripts/paired_mcnemar.py \
    --pairs "A=closed_set_reval_maxvit_s0_base.json,C=closed_set_reval_maxvit_s2_w03.json" \
           "Cprime=closed_set_reval_maxvit_s2_w01.json" \
    --heads "G1=evalhead_maxvit_s3_sc05.json,G2=evalhead_maxvit_s3_sc01.json" \
    --probe-dir output/void_class_results/probe --tag mcnemar --comparisons A:G1,C:G1,Cprime:G1,A:G2,G2:G1

说明：`--pairs` 给的是 full 空间结果（键 `pred_closed`），`--heads` 给的是 reordered
空间结果（键 `pred`）。以 `--heads` 的第一项作为参考空间。

依赖：numpy, scipy（缺 scipy 时退化为正态近似并标注）。
只读，不改动任何训练/模型代码。
"""

import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load(probe_dir, name):
    p = name if os.path.isabs(name) or os.path.sep in name else os.path.join(probe_dir, name)
    if not p.endswith(".json"):
        p += ".json"
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def pred_of(d):
    """取出逐样本预测：full 空间用 pred_closed，reordered 空间用 pred。"""
    for k in ("pred_closed", "pred"):
        if k in d and d[k]:
            return np.asarray(d[k])
    raise KeyError("该结果文件未保存逐样本预测（缺少 pred_closed / pred）")


def build_bijection(labels_ref, labels_other):
    """由同一样本位置的真值下标构造 other → ref 的映射，并校验零冲突、单射。"""
    m, conflict = {}, 0
    for a, b in zip(labels_other.tolist(), labels_ref.tolist()):
        if a in m and m[a] != b:
            conflict += 1
        m[a] = b
    return m, conflict, len(set(m.values())) == len(m)


def mcnemar(pred_a, pred_b, y):
    """返回 (仅 A 判对, 仅 B 判对, p)。"""
    a_ok = pred_a == y
    b_ok = pred_b == y
    n10 = int((a_ok & ~b_ok).sum())   # 仅前者判对
    n01 = int((~a_ok & b_ok).sum())   # 仅后者判对
    n = n01 + n10
    if n == 0:
        return n10, n01, 1.0, "exact"
    try:
        from scipy.stats import binomtest
        p = binomtest(n01, n, 0.5).pvalue
        kind = "exact"
    except Exception:
        # 正态近似（含连续性校正），仅在 scipy 不可用时退化使用
        z = (abs(n01 - n10) - 1) / np.sqrt(n)
        from math import erfc
        p = erfc(z / np.sqrt(2))
        kind = "normal-approx"
    return n10, n01, float(p), kind


def holm(items, alpha=0.05):
    """Holm–Bonferroni 逐步校正。items: [(name, p)]，返回 [(name, p, 是否显著)]。"""
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: items[i][1])
    m = len(items)
    still = True
    for rank, i in enumerate(order):
        name, p = items[i]
        thresh = alpha / (m - rank)
        sig = still and (p <= thresh)
        if not sig:
            still = False
        out[i] = (name, p, sig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", default="output/void_class_results/probe")
    ap.add_argument("--pairs", nargs="*", default=[],
                    help="full 空间结果，形如 name=file.json，逗号分隔")
    ap.add_argument("--heads", nargs="*", default=[],
                    help="reordered 空间结果，形如 name=file.json，逗号分隔")
    ap.add_argument("--comparisons", default="",
                    help="要做的比较，形如 A:G1,Cprime:G1（冒号前为前者）")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--tag", default="mcnemar")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    def parse(specs):
        out = []
        for s in specs:
            for part in s.split(","):
                part = part.strip()
                if not part:
                    continue
                name, _, f = part.partition("=")
                out.append((name.strip(), f.strip()))
        return out

    pair_specs = parse(args.pairs)
    head_specs = parse(args.heads)
    if not pair_specs or not head_specs:
        ap.error("必须同时给出 --pairs 与 --heads")

    pair_d = {n: load(args.probe_dir, f) for n, f in pair_specs}
    head_d = {n: load(args.probe_dir, f) for n, f in head_specs}

    ref_name = head_specs[0][0]
    y = np.asarray(head_d[ref_name]["labels"])
    n_test = len(y)
    print(f"参考空间: {ref_name}（reordered, {head_d[ref_name].get('head_classes', '?')} 类）  n_test={n_test}")

    # ---- 对齐 ----
    aligned = {}
    for name, d in pair_d.items():
        la = np.asarray(d["labels"])
        m, conflict, injective = build_bijection(y, la)
        if conflict or not injective:
            print(f"[拒绝] {name}: 映射冲突 {conflict} 次，单射={injective}。不可配对。")
            continue
        pr = pred_of(d)
        mapped = np.array([m.get(int(v), -1) for v in pr.tolist()])
        unmapped = int((mapped < 0).sum())
        if unmapped:
            print(f"[提示] {name}: {unmapped} 个预测落在参考空间之外（判给 void 类），按判错处理")
        aligned[name] = mapped
    for name, d in head_d.items():
        aligned[name] = pred_of(d)

    # ---- 同口径准确率 ----
    print("\n=== 同口径闭集准确率（对齐后） ===")
    acc = {}
    for name in list(pair_d) + list(head_d):
        if name not in aligned:
            continue
        acc[name] = float((aligned[name] == y).mean() * 100)
        print(f"  {name:<10} {acc[name]:.2f}%")

    # ---- McNemar ----
    comps = [c.strip() for c in args.comparisons.split(",") if c.strip()]
    results = []
    print("\n=== McNemar 配对检验 ===")
    for c in comps:
        a, _, b = c.partition(":")
        a, b = a.strip(), b.strip()
        if a not in aligned or b not in aligned:
            print(f"  跳过 {c}（缺结果）")
            continue
        n10, n01, p, kind = mcnemar(aligned[a], aligned[b], y)
        results.append((f"{a} vs {b}", p))
        print(f"  {a} vs {b}: 仅{b}判对={n01}  仅{a}判对={n10}  p={p:.3e} ({kind})")

    print(f"\n=== Holm–Bonferroni 校正（族系 α={args.alpha}，{len(results)} 次比较）===")
    corrected = holm(results, args.alpha)
    for name, p, sig in corrected:
        print(f"  {name:<18} p={p:.3e}  {'显著' if sig else '不显著'}")

    # ---- 逐类变化（首组比较）----
    if comps:
        a, _, b = comps[0].partition(":")
        a, b = a.strip(), b.strip()
        if a in aligned and b in aligned:
            oka = aligned[a] == y
            okb = aligned[b] == y
            per = collections.defaultdict(lambda: [0, 0])
            for c_, x1, x2 in zip(y.tolist(), oka.tolist(), okb.tolist()):
                r = per[c_]
                r[0] += x1
                r[1] += x2
            imp = sum(1 for r in per.values() if r[1] > r[0])
            dec = sum(1 for r in per.values() if r[1] < r[0])
            tie = sum(1 for r in per.values() if r[1] == r[0])
            print(f"\n=== 逐类正确样本数变化（{b} − {a}）===")
            print(f"  提升 {imp} 类 | 下降 {dec} 类 | 持平 {tie} 类 | 合计 {len(per)} 类")

    # ---- 分层（§4.7 表 6）----
    ref = head_d[ref_name]
    n_train = {}
    for k, v in ref.get("per_class", {}).items():
        n_train[int(k)] = v.get("n_train")
    print("\n=== 分层准确率（参考空间口径，闭集）===")
    bins = [("15–19", 15, 19), ("20–24", 20, 24), ("25–49", 25, 49), ("≥50", 50, 10 ** 9)]
    strata = {}
    for name in list(pair_d) + list(head_d):
        if name not in aligned:
            continue
        ok = aligned[name] == y
        row = {}
        for lab, lo, hi in bins:
            idx = np.array([i for i in range(n_test)
                            if n_train.get(int(y[i])) is not None and lo <= n_train[int(y[i])] <= hi])
            if len(idx) == 0:
                row[lab] = {"classes": 0, "samples": 0, "acc": None}
                continue
            cls = len(set(int(v) for v in y[idx].tolist()))
            row[lab] = {"classes": cls, "samples": int(len(idx)),
                        "acc": float(ok[idx].mean() * 100)}
        strata[name] = row
    for lab, lo, hi in bins:
        line = f"  {lab:<7}"
        for name in strata:
            r = strata[name][lab]
            line += f" | {name}={r['acc'] if r['acc'] is None else round(r['acc'], 2)}"
        r0 = strata[list(strata)[0]][lab]
        line += f"   (类数 {r0['classes']}, 样本 {r0['samples']})"
        print(line)

    # ---- 落盘 ----
    out = args.out or os.path.join(args.probe_dir, f"paired_{args.tag}.json")
    payload = {
        "tag": args.tag, "n_test": n_test, "closed_set_accuracy": acc,
        "mcnemar": [{"pair": n, "p": p, "significant_holm": s} for n, p, s in corrected],
        "strata": strata,
    }
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"\n✅ 已写出 {out}")


if __name__ == "__main__":
    main()
