# -*- coding: utf-8 -*-
"""
scripts/diag_t7_ckpt.py
=======================
表 7 FFD / Orc-Bert 复评塌缩（0.04%）的一次性定位脚本。**只读**，除诊断报告
JSON 外不写任何产物。

背景（2026-11-02 静态排查结论，全部已验证一致）：
  * 标签空间无错位：10.29（无 class-map）与 11.2（带 class-map）两次复评的
    labels 逐位 100% 一致；
  * 模型结构无差异：run_v2.build_model（训练侧）与 probe_common.build_eval_model
    （reval 侧）在 scheme 4 下 state_dict 键集与形状逐位一致（598 键，本地 diff）；
  * ckpt 在训练侧自证良好：train.py 测试前从磁盘 strict 回载 best ckpt
    （training/train.py L600-605），自述 73.98% 来自该文件；
  * 装载机制无差异：D 行（同为 scheme 4、同 reval 脚本）复评 76.49% 正常。
  ⇒ 逻辑上只剩「文件实际内容」与「运行环境（torch/timm 版本）」两个变量。

本脚本在**同一个进程**里回答四个问题：
  Q1 ckpt 文件本身健康吗？（md5 / mtime / 键数 / BN 统计 / 分类头统计 / eval_mask）
  Q2 训练侧完全相同的构造 + 装载 + build_loaders 管线，单视角准确率多少？
  Q3 reval 侧完全相同的构造 + 装载 + build_eval_loaders 管线，单视角准确率多少？
     （Q2 与 Q3 同进程 A/B：若分歧 → 管线差异；若一致且健康 → 对照 Q4）
  Q4 阳性对照：同进程评一个已知良好的 ckpt（如 D 行 s4_prune），多少？
     （Q3 塌缩 + Q4 正常 ⇒ 问题在该 ckpt 文件；Q3、Q4 都塌缩 ⇒ 环境问题）

用法（在**跑训练的同一个环境**里执行）：
    CUDA_VISIBLE_DEVICES=0 python scripts/diag_t7_ckpt.py \
        --ckpt output/table7/models/best_maxvit_t_t7_ffd_.pth \
        --class-map output/table7/class_map_t7_t7_ffd.json \
        --control-ckpt output/void_class_results/models/best_maxvit_t_s4_prune_.pth \
        --n-batches 40
"""
import os
import sys
import json
import hashlib
import argparse
import datetime

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _prefix_of(k):
    if k.startswith("backbone.classifier."):
        return "classifier"
    if k.startswith("backbone."):
        return "backbone"
    if k.startswith("classifier."):
        return "classifier"
    return k.split(".", 1)[0]


def inspect_sd(sd):
    """Q1：ckpt 内容健康度（BN / eval_mask / 分类头统计）。"""
    rep = {"n_keys": len(sd)}
    prefixes = {}
    for k in sd:
        p = _prefix_of(k)
        prefixes[p] = prefixes.get(p, 0) + 1
    rep["prefixes"] = prefixes

    # eval_mask buffer
    for k, v in sd.items():
        if k.endswith("eval_mask"):
            rep["eval_mask"] = {
                "key": k, "dtype": str(v.dtype), "numel": int(v.numel()),
                "true": int(v.sum()) if v.dtype == torch.bool else None,
            }
            break

    # BN 统计：未训练的 BN 表现为 running_mean≈0、running_var≈1、num_batches_tracked=0
    rm, rv, nbt = [], [], []
    for k, v in sd.items():
        if k.endswith("running_mean"):
            rm.append(float(v.float().abs().mean()))
        elif k.endswith("running_var"):
            rv.append(float(v.float().mean()))
        elif k.endswith("num_batches_tracked"):
            nbt.append(int(v))
    if rm:
        rep["bn"] = {"n_bn": len(rm),
                     "mean_abs_running_mean": sum(rm) / len(rm),
                     "mean_running_var": sum(rv) / len(rv),
                     "num_batches_tracked_min": min(nbt),
                     "num_batches_tracked_max": max(nbt)}

    # 分类头统计
    for k, v in sd.items():
        if k.endswith("classifier.head.weight") or k.endswith("head.weight"):
            rep["head_weight"] = {"key": k, "shape": list(v.shape),
                                  "mean": float(v.float().mean()),
                                  "std": float(v.float().std())}
            break
    return rep


def eval_batches(model, loader, device, n_batches):
    """单视角纯 argmax 的子集准确率（与 reval 口径一致）。"""
    model.eval()
    hit, tot = 0, 0
    with torch.no_grad():
        for bi, (inputs, labels) in enumerate(loader):
            if n_batches and bi >= n_batches:
                break
            out = model(inputs.to(device, non_blocking=True))
            logits = out[0] if isinstance(out, (tuple, list)) else out
            pred = logits.argmax(1).cpu()
            hit += int(pred.eq(labels).sum())
            tot += int(labels.numel())
    return 100.0 * hit / max(tot, 1), tot


def main():
    ap = argparse.ArgumentParser(description="表 7 复评塌缩一次性定位（只读）")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--class-map", default=None)
    ap.add_argument("--control-ckpt", default=None,
                    help="阳性对照：已知良好的 ckpt（如 D 行 best_maxvit_t_s4_prune_.pth）")
    ap.add_argument("--model", default="maxvit_t", choices=["maxvit_t", "fusion"])
    ap.add_argument("--scheme", type=int, default=4, choices=[3, 4])
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-batches", type=int, default=40)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=os.path.join(
        _ROOT, "output", "table7", "diag", "diag_t7_ckpt.json"))
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rep = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "ckpt": args.ckpt, "control_ckpt": args.control_ckpt,
           "class_map": args.class_map}
    print("=" * 70)

    # ---- 版本环境（Q1 前置：训练/复评环境是否一致）----
    import torchvision
    rep["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                       "torchvision": torchvision.__version__}
    try:
        import timm
        rep["versions"]["timm"] = timm.__version__
    except Exception:
        pass
    print(f"[env] {rep['versions']}")

    # ---- Q1：文件与内容 ----
    st = os.stat(args.ckpt)
    rep["file"] = {"md5": _md5(args.ckpt), "size": st.st_size,
                   "mtime": datetime.datetime.fromtimestamp(
                       st.st_mtime).isoformat(timespec="seconds")}
    print(f"[Q1] file md5={rep['file']['md5']} size={rep['file']['size']} "
          f"mtime={rep['file']['mtime']}")
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and ("state_dict" in sd or "model_state_dict" in sd):
        sd = sd.get("state_dict") or sd.get("model_state_dict")
    rep["ckpt_content"] = inspect_sd(sd)
    print(f"[Q1] content: {json.dumps(rep['ckpt_content'], ensure_ascii=False)}")

    # ---- 类别映射（与训练/class-map 同源）----
    from utils.config import get_config
    cfg = get_config()
    if args.class_map and os.path.exists(args.class_map):
        with open(args.class_map, encoding="utf-8") as f:
            cmap = json.load(f)
        c2i = {str(k): int(v) for k, v in cmap["class_to_idx"].items()}
        print(f"[map] 复用训练期映射: {args.class_map} "
              f"(head={cmap['head_classes']}, space={cmap.get('space')})")
    else:
        from training.void_class import build_class_to_idx
        root = cfg["data"]["processed_root"]
        if not os.path.isabs(root):
            root = os.path.join(_ROOT, root)
        c2i, _info = build_class_to_idx(root, "eval_only")
        print("[map] 未提供 class-map，本地重推导 eval_only（仅供对照）")
    n_classes = len(c2i)

    # ---- Q2：训练侧构造 + 训练侧 build_loaders ----
    from types import SimpleNamespace
    import training.run_v2 as rv
    targs = SimpleNamespace(
        model=args.model, scheme=args.scheme, head_type="linear",
        margin_s=30.0, margin_m=0.35, subcenters=1, subcenter_neg_margin=0.5,
        supcon_dim=128, supcon_hidden=256, supcon_pos="view",
        supcon_void_neg=0)
    modelT = rv.build_model(args.model, n_classes, targs, eval_mask=None).to(device)
    try:
        modelT.load_state_dict(sd, strict=True)           # 与 train.py L603 同口径
        rep["q2_load"] = "strict=True OK"
    except Exception as e:
        rep["q2_load"] = f"strict=True FAIL: {e}"
        inc = modelT.load_state_dict(sd, strict=False)
        rep["q2_load"] += (f" | missing={len(inc.missing_keys)} "
                           f"unexpected={len(inc.unexpected_keys)}")
    print(f"[Q2] load: {rep['q2_load']}")
    _, _, test_loader_T = rv.build_loaders(cfg, c2i, args.img_size,
                                           args.batch_size, two_crop=False)
    acc2, n2 = eval_batches(modelT, test_loader_T, device, args.n_batches)
    rep["q2_trainpath_acc"] = {"acc": acc2, "n": n2}
    print(f"[Q2] 训练侧管线 单视角子集准确率 = {acc2:.2f}%  (n={n2})")
    del modelT
    torch.cuda.empty_cache()

    # ---- Q3：reval 侧构造 + reval 侧 loader（与 reval_eval_head.py 逐行同口径）----
    from probe_common import build_eval_model, build_eval_loaders
    from reval_eval_head import _remap_legacy_classifier_keys
    modelR = build_eval_model(args.model, n_classes, scheme=args.scheme,
                              supcon_pos="view",
                              supcon_void_neg=1 if args.scheme == 3 else 0).to(device)
    # 与修复后的 reval_eval_head.py 口径一致：重映射只在 scheme 3 执行。
    # scheme 4 用原生 backbone.classifier.{0..5}.* 结构，重映射会毁掉分类头。
    if args.scheme == 3:
        legacy_sd, n_remap = _remap_legacy_classifier_keys(sd)
    else:
        legacy_sd, n_remap = sd, 0
    model_keys = set(modelR.state_dict().keys())
    filtered = {k: v for k, v in legacy_sd.items() if k in model_keys}
    inc = modelR.load_state_dict(filtered, strict=False)
    mk = len(model_keys)
    stat0 = {}
    for k in inc.missing_keys:
        stat0[_prefix_of(k)] = stat0.get(_prefix_of(k), 0) + 1
    rep["q3_load"] = {"n_remap": n_remap,
                      "load_rate": f"{(mk - len(inc.missing_keys)) / mk * 100:.1f}%",
                      "missing_by_prefix": stat0}
    print(f"[Q3] reval 侧装载: remap={n_remap} "
          f"load_rate={rep['q3_load']['load_rate']} missing={stat0}")
    root = cfg["data"]["processed_root"]
    if not os.path.isabs(root):
        root = os.path.join(_ROOT, root)
    _, test_loader_R = build_eval_loaders(cfg, c2i, args.img_size,
                                          args.batch_size, root=root)
    acc3, n3 = eval_batches(modelR, test_loader_R, device, args.n_batches)
    rep["q3_revalpath_acc"] = {"acc": acc3, "n": n3}
    print(f"[Q3] reval 侧管线 单视角子集准确率 = {acc3:.2f}%  (n={n3})")
    del modelR
    torch.cuda.empty_cache()

    # ---- Q4：阳性对照 ----
    if args.control_ckpt and os.path.exists(args.control_ckpt):
        sdc = torch.load(args.control_ckpt, map_location="cpu", weights_only=False)
        if isinstance(sdc, dict) and ("state_dict" in sdc or "model_state_dict" in sdc):
            sdc = sdc.get("state_dict") or sdc.get("model_state_dict")
        rep["control_file"] = {"md5": _md5(args.control_ckpt), "n_keys": len(sdc)}
        modelC = build_eval_model(args.model, n_classes, scheme=args.scheme,
                                  supcon_pos="view",
                                  supcon_void_neg=1 if args.scheme == 3 else 0).to(device)
        lc, _ = (_remap_legacy_classifier_keys(sdc)
                 if args.scheme == 3 else (sdc, 0))
        fc = {k: v for k, v in lc.items() if k in model_keys}
        incc = modelC.load_state_dict(fc, strict=False)
        statc = {}
        for k in incc.missing_keys:
            statc[_prefix_of(k)] = statc.get(_prefix_of(k), 0) + 1
        rep["q4_control"] = {"missing_by_prefix": statc}
        acc4, n4 = eval_batches(modelC, test_loader_R, device, args.n_batches)
        rep["q4_control"]["acc"] = acc4
        rep["q4_control"]["n"] = n4
        print(f"[Q4] 对照 ckpt 子集准确率 = {acc4:.2f}%  (n={n4}) missing={statc}")
        del modelC
        torch.cuda.empty_cache()
    else:
        print("[Q4] 未提供 --control-ckpt，跳过阳性对照")

    # ---- 判读 ----
    print("=" * 70)
    print("判读指引（已按 2026-11-02 修复同步：重映射只在 scheme 3 执行）：")
    print("  Q2≈74% 且 Q3≈74% 且 Q4≈76% → 训练侧/复评侧/对照 ckpt 三路都健康")
    print("                       ⇒ 修复生效；用修复后的 reval_eval_head.py 重跑")
    print("                         FFD/Orc-Bert（及 D 行 sanity check）即可拿到真实值。")
    print("  Q2≈74% 且 Q3≈0%           → 复评侧重映射仍在误伤（本脚本未同步修复，")
    print("                         或 reval_eval_head.py 未更新）；回到脚本装载段核对。")
    print("  Q2≈0% 且 Q3≈0%           → ckpt 文件内容坏（看 Q1 的 BN 统计：")
    print("                          num_batches_tracked=0 / running_var≈1 ⇒ 存的是未训练权重）")
    print("  Q4≈76% 且 Q3≈0%          → 环境正常、FFD/Orc-Bert 该 ckpt 文件坏（锁定 ckpt 本身）")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"✅ 诊断报告已写出 {args.out}")


if __name__ == "__main__":
    main()
