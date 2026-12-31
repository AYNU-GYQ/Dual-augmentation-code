# -*- coding: utf-8 -*-
"""
scripts/measure_cost.py
=======================
论文表 6「训练与推理开销」的**只读式**测量脚本（**不产出任何权重**）。

为什么必须新写
--------------
既有 `result_*.json` 的字段已全部扫描确认：只有 `train_losses` / `train_accuracies` /
`val_accuracies` 三条长度 80 的曲线与 `vc_finished_at` 时间戳，
**不含任何耗时或显存字段**。表 6 的三列无法从既有产物回填，只能新测。

隔离声明
--------
* 只 import 使用 `training/run_v2.py` 的 `build_model` / `build_loaders`，
  **不修改**该文件，也不改动其任何默认行为；
* **从不调用 `torch.save`**，不写 `output/void_class_results/models/`；
  唯一写出的产物是 `--out` 指定的 JSON（默认落在 `output/cost/`）；
* 被测模型在进程内构造后即丢弃，既有 ckpt 的 md5 不受任何影响。

两种口径（对应论文 §4.7）
------------------------
`--rows` 里显式给出每行的 batch-size，从而决定走哪一个口径：

    口径 I  （相同 batch-size，按原图计）
        A=scheme0:bs64  D=scheme4:bs64  G=scheme3:bs64
        → G 行每批送进网络 128 张（32 原图×2 视图 ×2），显存约为 A 行的两倍。
    口径 II （相同每批网络输入张数）
        A=scheme0:bs64  D=scheme4:bs64  G=scheme3:bs32
        → G 行每批 32 原图×2 视图 = 64 张，与 A 行的 64 张持平，显存可比。

两种口径下**每轮处理的原图数相同**（都完整过一遍训练集），
故单轮耗时在两种口径下都约为 A 行的两倍；差异只在显存。论文两种口径均予报告。

用法
----
    # 口径 II（可比显存，主口径）
    CUDA_VISIBLE_DEVICES=0 python scripts/measure_cost.py \\
        --rows "A=scheme0:bs64,D=scheme4:bs64,G=scheme3:bs32" \\
        --model maxvit_t --epochs 1 --warmup 2 --amp 1 \\
        --tag cost_matched --out output/cost/cost_maxvit_t_matched.json

    # 冒烟（本地 CPU，只跑 2 个 batch；⚠️ 数字不可用于论文）
    python scripts/measure_cost.py --rows "A=scheme0:bs4" --max-train-batches 2 \\
        --max-infer-batches 2 --smoke

输出字段见 README_STUB 常量。
"""
import os
import sys
import json
import time
import argparse
import datetime

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from utils.config import get_config                                   # noqa: E402
from utils.seed import set_seed                                       # noqa: E402
from training.run_v2 import build_model, build_loaders                # noqa: E402
from training.void_class import (build_class_to_idx, split_eval_void,  # noqa: E402
                                 load_full_mapping, SupConLoss)
from training.tta import tta_predict, build_tta_config                # noqa: E402
from training.losses import build_criterion                           # noqa: E402

README_STUB = {
    "row": "", "scheme": 0, "model": "", "batch_size": 0, "two_crop": False,
    "params_total": 0, "train_sec_per_epoch": 0.0, "train_images_per_epoch": 0,
    "batches_per_epoch": 0, "batches_measured": 0,
    "train_sec_per_epoch_extrapolated": None, "peak_mem_mb": 0.0,
    "infer_ms_per_image_single": 0.0, "infer_ms_per_image_tta": 0.0,
    "tta_n_views": 0, "gpu_name": "", "torch_version": "", "amp": False,
    "caliber": "", "measured_on": "",
}


def parse_rows(spec: str):
    """
    "A=scheme0:bs64,D=scheme4:bs64,G=scheme3:bs32"
    → [("A", 0, 64), ("D", 4, 64), ("G", 3, 32)]
    """
    rows = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, rhs = item.split("=", 1)
        parts = rhs.split(":")
        scheme = int(parts[0].lower().replace("scheme", ""))
        bs = int(parts[1].lower().replace("bs", "")) if len(parts) > 1 else None
        rows.append((name.strip(), scheme, bs))
    if not rows:
        raise SystemExit("--rows 解析结果为空")
    return rows


def _space_for(scheme, supcon_void_neg=1):
    """与 training/run_v2.py:367-374 完全一致，勿改。"""
    if scheme == 4:
        return "eval_only"
    if scheme == 3 and supcon_void_neg == 0:
        return "eval_only"
    if scheme == 3:
        return "reordered"
    return "full"


def _make_optimizer(model, cfg):
    import torch.optim as optim
    lr = float(cfg['training'].get('lr', 1e-4))
    wd = float(cfg['optimizer'].get('weight_decay', 1e-5))
    return optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


def _forward_loss(model, inputs, labels, scheme, n_eval, supcon_crit,
                  supcon_weight, two_crop, criterion):
    """复刻 train_supcon.py 的 _step() 与 train_model 的 CE 步，保证开销可比。"""
    if scheme == 3:
        if two_crop:
            logits, proj = model(inputs, labels)
            n_view = proj.size(0) // labels.size(0)
            sc_labels = labels.repeat(n_view)
        else:
            logits, proj = model(inputs, labels, return_proj=True)
            sc_labels = labels
        eval_rows = labels < n_eval
        if bool(eval_rows.any()):
            ce = torch.nn.functional.cross_entropy(
                logits[eval_rows], labels[eval_rows], label_smoothing=0.1)
        else:
            ce = logits.sum() * 0.0
        sc = supcon_crit(proj, sc_labels) if supcon_weight > 0 else torch.zeros(
            (), device=logits.device)
        return ce + supcon_weight * sc
    out = model(inputs)
    logits = out[0] if isinstance(out, (tuple, list)) else out
    return criterion(logits, labels)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_train(model, loader, device, scheme, n_eval, supcon_crit,
                  supcon_weight, two_crop, criterion, epochs, warmup,
                  max_batches, amp, cfg):
    opt = _make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler('cuda', enabled=(amp and device.type == "cuda"))
    autocast = (lambda: torch.amp.autocast('cuda', enabled=(amp and device.type == "cuda")))

    model.train()
    total_batches = len(loader)
    limit = max_batches if max_batches and max_batches > 0 else total_batches * epochs
    limit = min(limit, total_batches * epochs)

    # ---- warmup：把 CUDA kernel 编译、显存池扩张等一次性开销排除在外 ----
    done = 0
    for batch_idx, (inputs, labels) in enumerate(loader):
        if done >= warmup:
            break
        if (labels == -1).any():
            keep = labels != -1
            inputs, labels = inputs[keep], labels[keep]
            if inputs.size(0) == 0:
                continue
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        opt.zero_grad()
        with autocast():
            loss = _forward_loss(model, inputs, labels, scheme, n_eval,
                                 supcon_crit, supcon_weight, two_crop, criterion)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        done += 1

    # ---- 正式计时 ----
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    t0 = time.perf_counter()
    measured = 0
    ep = 0
    while measured < limit:
        ep += 1
        for inputs, labels in loader:
            if measured >= limit:
                break
            if (labels == -1).any():
                keep = labels != -1
                inputs, labels = inputs[keep], labels[keep]
                if inputs.size(0) == 0:
                    continue
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad()
            with autocast():
                loss = _forward_loss(model, inputs, labels, scheme, n_eval,
                                     supcon_crit, supcon_weight, two_crop, criterion)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            measured += 1
    _sync(device)
    sec = time.perf_counter() - t0

    peak_mb = (torch.cuda.max_memory_allocated(device) / 1024 ** 2
               if device.type == "cuda" else 0.0)
    images_per_epoch = len(loader.dataset)
    per_epoch = sec * total_batches / max(measured, 1)
    return {
        "train_sec_per_epoch": per_epoch,
        "train_images_per_epoch": images_per_epoch,
        "batches_per_epoch": total_batches,
        "batches_measured": measured,
        "train_sec_per_epoch_extrapolated": (per_epoch if measured < total_batches * epochs
                                             else None),
        "peak_mem_mb": peak_mb,
        "epochs_timed": ep,
    }


@torch.no_grad()
def measure_infer(model, loader, device, max_batches, amp, tta_cfg):
    model.eval()
    limit = max_batches if max_batches and max_batches > 0 else len(loader)
    autocast = (lambda: torch.amp.autocast('cuda', enabled=(amp and device.type == "cuda")))

    def _run(use_tta):
        n_img, seen = 0, 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _sync(device)
        t0 = time.perf_counter()
        for bi, (inputs, labels) in enumerate(loader):
            if seen >= limit:
                break
            inputs = inputs.to(device, non_blocking=True)
            with autocast():
                if use_tta:
                    _ = tta_predict(model, inputs, scales=tta_cfg["scales"],
                                    rotations=tta_cfg["rotations"],
                                    amp=(amp and device.type == "cuda"))
                else:
                    _ = model(inputs)
            n_img += int(inputs.size(0))
            seen += 1
        _sync(device)
        sec = time.perf_counter() - t0
        return (1000.0 * sec / max(n_img, 1)), n_img

    ms_single, n1 = _run(False)
    ms_tta, n2 = _run(True)
    return {"infer_ms_per_image_single": ms_single,
            "infer_ms_per_image_tta": ms_tta,
            "infer_images_single": n1, "infer_images_tta": n2,
            "tta_n_views": len(tta_cfg["scales"]) * len(tta_cfg["rotations"])}


def parse_args():
    ap = argparse.ArgumentParser(description="表 6 开销测量（只读，不产出权重）")
    ap.add_argument("--rows", required=True,
                    help='如 "A=scheme0:bs64,D=scheme4:bs64,G=scheme3:bs32"')
    ap.add_argument("--model", choices=["fusion", "maxvit_t"], default="maxvit_t")
    ap.add_argument("--caliber", default="", help="口径标注（I / II），仅写入 JSON 备查")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--max-train-batches", type=int, default=0, help="0=跑满")
    ap.add_argument("--max-infer-batches", type=int, default=0, help="0=跑满测试集")
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="cost")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="冒烟模式：强制小 batch、短跑，并在 JSON 里标注不可用于论文")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = get_config()
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda":
        print("⚠️ 未检测到 CUDA：本轮数字为 CPU 计时，"
              "**不可用于论文表 6**，仅用于验证脚本可跑通。")

    if args.data_root:
        cfg['data']['processed_root'] = args.data_root
    processed_root = cfg['data']['processed_root']
    if not os.path.isabs(processed_root):
        processed_root = os.path.join(_ROOT, processed_root)

    image_size = int(args.img_size or cfg['augmentation']['train']['image_size'])
    tta_cfg = build_tta_config(cfg.get('tta'))
    label_smoothing = float(cfg.get('loss', {}).get('label_smoothing', 0.1))
    cfg.setdefault('loss', {})['label_smoothing'] = label_smoothing

    rows = parse_rows(args.rows)
    results = []
    out_path = args.out or os.path.join(_ROOT, "output", "cost",
                                        f"cost_{args.model}_{args.tag}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    def _dump_partial():
        """每测完一行就落盘一次：后面行 OOM/中断不丢已测数据。"""
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"tag": args.tag, "rows": results,
                       "partial": len(results) < len(rows)},
                      f, indent=2, ensure_ascii=False)

    full_map = load_full_mapping(processed_root)
    eval_names, void_names = split_eval_void(processed_root, full_map)

    for name, scheme, bs in rows:
        bs = int(bs or cfg['training']['batch_size'])
        if args.smoke:
            bs = min(bs, 4)
        space = _space_for(scheme, supcon_void_neg=1)
        c2i, info = build_class_to_idx(processed_root, space)
        head_classes = info["n_eval"] if scheme in (3, 4) else info["n_total"]
        n_eval = info["n_eval"]

        two_crop = (scheme == 3)   # 本文 view 模式；与 run_v2.py:403 一致
        train_loader, _, test_loader = build_loaders(
            cfg, c2i, image_size, bs, two_crop=two_crop)

        model = build_model(args.model, head_classes,
                            argparse.Namespace(
                                scheme=scheme, head_type="linear", margin_s=30.0,
                                margin_m=0.35, subcenters=1,
                                subcenter_neg_margin=0.5,
                                supcon_dim=128, supcon_hidden=256),
                            eval_mask=None)
        model = model.to(device)
        params_total = sum(p.numel() for p in model.parameters())

        criterion = build_criterion(cfg.get('loss'), num_classes=head_classes)
        supcon_crit = SupConLoss(temperature=0.07, pos_mode="view") if scheme == 3 else None
        supcon_weight = 0.5 if scheme == 3 else 0.0

        print(f"\n===== 行 {name} | scheme {scheme} | bs {bs} | two_crop {two_crop} "
              f"| head {head_classes} | params {params_total/1e6:.3f} M =====")

        tr = measure_train(model, train_loader, device, scheme, n_eval, supcon_crit,
                           supcon_weight, two_crop, criterion, args.epochs,
                           args.warmup, args.max_train_batches, bool(args.amp), cfg)
        inf = measure_infer(model, test_loader, device, args.max_infer_batches,
                            bool(args.amp), tta_cfg)

        rec = dict(README_STUB)
        rec.update({
            "row": name, "scheme": scheme, "model": args.model,
            "batch_size": bs, "two_crop": two_crop,
            "head_classes": head_classes,
            "params_total": int(params_total),
            "train_sec_per_epoch": round(tr["train_sec_per_epoch"], 4),
            "train_images_per_epoch": tr["train_images_per_epoch"],
            "batches_per_epoch": tr["batches_per_epoch"],
            "batches_measured": tr["batches_measured"],
            "train_sec_per_epoch_extrapolated": (
                round(tr["train_sec_per_epoch_extrapolated"], 4)
                if tr["train_sec_per_epoch_extrapolated"] is not None else None),
            "peak_mem_mb": round(tr["peak_mem_mb"], 2),
            "infer_ms_per_image_single": round(inf["infer_ms_per_image_single"], 4),
            "infer_ms_per_image_tta": round(inf["infer_ms_per_image_tta"], 4),
            "infer_images_single": inf["infer_images_single"],
            "infer_images_tta": inf["infer_images_tta"],
            "tta_n_views": inf["tta_n_views"],
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "",
            "torch_version": torch.__version__,
            "amp": bool(args.amp) and device.type == "cuda",
            "caliber": args.caliber,
            "smoke": bool(args.smoke),
            "measured_on": device.type,
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        })
        results.append(rec)
        _dump_partial()
        print(json.dumps({k: rec[k] for k in
                          ("row", "batch_size", "params_total",
                           "train_sec_per_epoch", "peak_mem_mb",
                           "infer_ms_per_image_single", "infer_ms_per_image_tta")},
                         ensure_ascii=False))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n✅ 已写出 {out_path}")


if __name__ == "__main__":
    main()
