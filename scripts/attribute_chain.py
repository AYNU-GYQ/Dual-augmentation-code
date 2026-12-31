# -*- coding: utf-8 -*-
"""
scripts/attribute_chain.py
==========================
把表 3 的「总增益」拆成四段可逐项相减的分量，并输出可直接粘贴的 Markdown。

为什么要单独一个脚本
--------------------
+1.08pp（G1 − A）是方法效应与口径效应的混合物，论文不能这样报告。正确做法是把
它沿一条**望远镜式（telescoping）归因链**拆开，链条上每一环都对应表 3 的一行、
且相邻两行只差一个因素：

    Δ_protocol = B_closed − A_open     闭集评测协议（零训练，命题 1）
    Δ_prune    = D_closed − B_closed   丢弃 void 类及其 48,045 张图
    Δ_contrast = F_closed − D_closed   加入双增广 SupCon（负样本池不含 void）
    Δ_void     = G1_closed − F_closed  负样本池纳入 void 类（贡献 C2）
    ─────────────────────────────────────────────────────────
    合计        = G1_closed − A_open    恒等式，脚本会校验两端是否相等

链条成立的前提（代码侧已确认，见 training/run_v2.py:365-378）：
    * scheme 4（D 行）与 scheme 3 + --supcon-void-neg 0（F 行）都走 space="eval_only"，
      即训练批次里**都不含 void 类图像**，二者只差 SupCon 损失；
    * scheme 3（G1）走 space="reordered"，void 图像作为负样本进入批次但不作分类目标；
    * E 行（--supcon-pos label）不在这条链上，它单独回答「原版 SupCon 是否失效」，
      与 G1 只差正样本构造方式。

⚠️ 硬性要求：链条上所有数字必须来自**同一套评测口径**（同为训练记录口径，
或同为独立复评口径）。混用会让 Δ 变成无意义的值。脚本会打印每个数字的来源文件
与口径字段，便于投稿前逐格核验。

用法
----
    python scripts/attribute_chain.py \
        --items A=closed_set_reval_maxvit_s0_base.json \
                B=closed_set_reval_maxvit_s0_base.json \
                D=evalhead_maxvit_s4_prune.json \
                F=evalhead_maxvit_s3_f_novoid.json \
                G1=evalhead_maxvit_s3_sc05.json \
        --a-open-key open_set_accuracy \
        --probe-dir output/void_class_results/probe

    # 只做训练记录口径的粗看（无 B 行时链条从 D 起算）
    python scripts/attribute_chain.py --items A=...,D=...,F=...,G1=... --no-protocol

输出：控制台 + <probe-dir>/attribute_chain_<tag>.json
"""
import os
import json
import argparse


ACC_KEYS = ("closed_set_accuracy", "accuracy", "test_accuracy",
            "closed_acc", "acc_closed")
OPEN_KEYS = ("open_set_accuracy", "open_acc", "acc_open", "test_accuracy")


def load(probe_dir, name):
    p = name if (os.path.isabs(name) or os.path.sep in name) else os.path.join(probe_dir, name)
    if not p.endswith(".json"):
        p += ".json"
    if not os.path.exists(p):
        raise SystemExit(f"找不到结果文件: {p}")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh), p


def pick(d, keys):
    for k in keys:
        if k in d and isinstance(d[k], (int, float)):
            return float(d[k]), k
    return None, None


def main():
    ap = argparse.ArgumentParser(description="表 3 归因链拆解")
    ap.add_argument("--items", nargs="*", required=True,
                    help="形如 KEY=file.json，KEY 取 A/B/C/Cprime/D/E/F/G1/G2")
    ap.add_argument("--probe-dir", default="output/void_class_results/probe")
    ap.add_argument("--no-protocol", action="store_true",
                    help="无 B 行时跳过 Δ_protocol，链条从 D 起算")
    ap.add_argument("--open-for", nargs="*", default=["A"],
                    help="这些条目取**开放集**准确率（默认只有 A）。"
                         "B 行的 closed 与 A 行的 open 常来自同一个复评 JSON，"
                         "此时用默认设置即可。")
    ap.add_argument("--digits", type=int, default=2)
    ap.add_argument("--tag", default="chain")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    items = {}
    for it in args.items:
        if "=" not in it:
            raise SystemExit(f"--items 元素需形如 KEY=file.json，收到: {it}")
        k, v = it.split("=", 1)
        items[k.strip()] = v.strip()

    vals, srcs = {}, {}
    print("=" * 72)
    print("各配置取值（同一口径内相减）")
    print("=" * 72)
    for k, f in items.items():
        d, p = load(args.probe_dir, f)
        if k in args.open_for:
            acc, kk = pick(d, OPEN_KEYS)
            if acc is None:            # 复评 JSON 没记 open 口径则退回闭集值并告警
                acc, kk = pick(d, ACC_KEYS)
                print(f"⚠️ {os.path.basename(p)} 无开放集字段，{k} 退回闭集值")
        else:
            acc, kk = pick(d, ACC_KEYS)
        if acc is None:
            raise SystemExit(f"{p} 中没有可用的准确率字段（试过 {ACC_KEYS}）")
        vals[k] = acc
        srcs[k] = (p, kk, d.get("tta"), d.get("space"))
        print(f"  {k:<7} = {acc:>7.{args.digits}f}%   来源 {os.path.basename(p)} [{kk}]")
    print()

    fmt = lambda x: f"{x:+.{args.digits}f}"
    chain = []

    if not args.no_protocol and "A" in vals and "B" in vals:
        chain.append(("Δ_protocol", "B − A", "闭集评测协议（零训练）",
                      vals["B"] - vals["A"]))
    elif not args.no_protocol and "A" in vals and "B" not in vals:
        print("⚠️ 未提供 B 行，跳过 Δ_protocol（若要计入，请把 B 行复评结果也传入）")

    if "D" in vals and ("B" in vals or "A" in vals):
        chain.append(("Δ_prune", "D − B" if "B" in vals else "D − A",
                      "丢弃 void 类及 48,045 张图",
                      vals["D"] - (vals.get("B", vals.get("A")))))
    if "F" in vals and "D" in vals:
        chain.append(("Δ_contrast", "F − D",
                      "加入双增广 SupCon（负样本池不含 void）",
                      vals["F"] - vals["D"]))
    if "G1" in vals and "F" in vals:
        chain.append(("Δ_void", "G1 − F",
                      "负样本池纳入 void 类（贡献 C2）",
                      vals["G1"] - vals["F"]))

    missing = [x for x in ("B", "D", "F", "G1") if x not in vals]
    if missing:
        print(f"⚠️ 缺行 {missing} —— 链条不完整，以下仅为已有环节的预览，"
              f"不可直接写进论文。")
        print()

    print("=" * 72)
    print("归因链拆解")
    print("=" * 72)
    total = 0.0
    for name, expr, desc, val in chain:
        print(f"  {name:<12} = {expr:<8} {fmt(val):>8} pp   {desc}")
        total += val

    base = vals.get("A")
    print("-" * 72)
    print(f"  {'合计':<12} = {'Σ':<8} {fmt(total):>8} pp")
    if base is not None:
        direct = vals["G1"] - base
        print(f"  直接相减      G1 − A   {fmt(direct):>8} pp")
        gap = abs(total - direct)
        flag = "✅ 一致" if gap < 1e-6 else f"⚠️ 相差 {gap:.4f} pp（口径混用？）"
        print(f"  恒等式校验: ΣΔ  vs  G1 − A   -> {flag}")

    if "E" in vals:
        print("-" * 72)
        print(f"  E 行（原版 SupCon，批次内同类共现） = {vals['E']:.{args.digits}f}%")
        print(f"    G1 − E = {fmt(vals['G1'] - vals['E'])} pp"
              f"  （双增广相对原版 SupCon 的增益，实证 §3.2 的失效论断）")
        print(f"    E − D  = {fmt(vals['E'] - vals['D'])} pp"
              f"  （原版 SupCon 相对删类基线，预期接近 0 甚至为负）")

    # ---------- Markdown ----------
    print()
    print("=" * 72)
    print("可直接粘贴的 Markdown（表 3 归因小节）")
    print("=" * 72)
    print("| 分量 | 计算式 | 数值 (pp) | 含义 |")
    print("|---|---|---:|---|")
    for name, expr, desc, val in chain:
        print(f"| {name} | {expr} | {fmt(val)} | {desc} |")
    print(f"| **合计** | Σ | **{fmt(total)}** | 与 G1 − A 恒等 |")

    out_dir = args.probe_dir
    os.makedirs(out_dir, exist_ok=True)
    fpath = args.out or os.path.join(out_dir, f"attribute_chain_{args.tag}.json")
    with open(fpath, "w", encoding="utf-8") as fh:
        json.dump({
            "values": vals,
            "sources": {k: {"file": v[0], "key": v[1], "tta": v[2], "space": v[3]}
                        for k, v in srcs.items()},
            "chain": [{"name": n, "expr": e, "desc": d, "pp": v}
                      for n, e, d, v in chain],
            "total_pp": total,
            "direct_g1_minus_a_pp": (vals["G1"] - base) if base is not None else None,
        }, fh, indent=2, ensure_ascii=False)
    print(f"\n产物: {fpath}")


if __name__ == "__main__":
    main()
