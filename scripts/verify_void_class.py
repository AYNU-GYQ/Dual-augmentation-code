"""临时验证脚本（跑完连同合成数据一起删除）。"""
import os, sys, json, shutil
import numpy as np
import torch
import torch.nn as nn

ROOT = r"F:\OBWX"
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "_tmp_verify", "ds")
OUT = os.path.join(ROOT, "_tmp_verify", "out")
os.makedirs(OUT, exist_ok=True)

from PIL import Image

CLASSES = ["k000", "k001", "k002", "k003", "k004", "k005"]   # 前3=eval 后3=void
IMG = 64
TRAIN_PER = 6
EVAL_PER = 3


def make_data():
    if os.path.isdir(os.path.join(ROOT, "_tmp_verify")):
        shutil.rmtree(os.path.join(ROOT, "_tmp_verify"))
    os.makedirs(OUT, exist_ok=True)
    for split, cls_list, per in [("train", CLASSES, TRAIN_PER),
                                 ("val", CLASSES[:3], EVAL_PER),
                                 ("test", CLASSES[:3], EVAL_PER)]:
        for c in cls_list:
            d = os.path.join(DATA, split, c)
            os.makedirs(d, exist_ok=True)
            for i in range(per):
                arr = np.random.randint(0, 255, (IMG, IMG, 3), dtype=np.uint8)
                Image.fromarray(arr).save(os.path.join(d, f"{i:04d}.jpg"))
    with open(os.path.join(DATA, "class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({"class_to_idx": {c: i for i, c in enumerate(CLASSES)}}, f)
    print("synthetic data ready:", DATA)


make_data()

from training.void_class import (build_class_to_idx, build_eval_mask,
                                 build_class_weights, split_eval_void,
                                 load_full_mapping, TwoCropDataset, SupConLoss)
from data.dataset import OBWXDataset
from torch.utils.data import DataLoader


class ToyTransform:
    """
    只用 ToTensor + /255，不依赖 albumentations。

    本机 albumentations 2.0.8 已移除 A.cv2，而 data.dataset.get_transform 的默认
    分支引用了 A.cv2.BORDER_CONSTANT —— 这是与本任务无关的**既有环境不兼容**。
    验证三方案的代码路径不需要真实增强，所以这里换成最简单的确定性变换。
    """

    def __call__(self, image):
        return {"image": torch.from_numpy(np.asarray(image))
                .permute(2, 0, 1).float().div(255.0)}


tf_train = ToyTransform()
tf_eval = ToyTransform()

OK = []
def check(name, cond, extra=""):
    OK.append((name, bool(cond)))
    print(("  PASS  " if cond else "  FAIL  ") + name + ((" | " + str(extra)) if extra else ""))

print("\n=== 1. 类别划分 / 掩码 / 类权 ===")
full_map = load_full_mapping(DATA)
eval_names, void_names = split_eval_void(DATA, full_map)
check("eval=3 void=3", len(eval_names) == 3 and len(void_names) == 3,
      f"eval={eval_names} void={void_names}")

c2i_full, info_full = build_class_to_idx(DATA, "full")
c2i_re, info_re = build_class_to_idx(DATA, "reordered")
check("full 顺序=原始 6 类且总数不变", info_full["n_total"] == 6 and info_full["n_void"] == 3)
check("reordered: eval 在前 [0,3)", sorted(c2i_re[n] for n in eval_names) == [0, 1, 2],
      str([c2i_re[n] for n in eval_names]))
check("reordered: void 在 [3,6)", sorted(c2i_re[n] for n in void_names) == [3, 4, 5])
check("reordered 未丢类", len(c2i_re) == 6)

mask = build_eval_mask(c2i_full, eval_names, n_total=6)
check("掩码 True 数 = 3", int(mask.sum()) == 3, mask.tolist())
check("掩码位置 = 前三", bool(mask[:3].all()) and not bool(mask[3:].any()))

w = build_class_weights(c2i_full, eval_names, w_eval=1.0, w_void=0.3, n_total=6)
check("类权 eval=1.0 void=0.3",
      bool((w[:3] == 1.0).all() and (w[3:] == 0.3).all()), w.tolist())

print("\n=== 2. 训练数据一张都没丢 ===")
tr_ds = OBWXDataset(DATA, "train", c2i_full, tf_train, None, IMG)
check("full 空间 train 样本 = 6类×6张 = 36", len(tr_ds) == 36, len(tr_ds))
tr_re = OBWXDataset(DATA, "train", c2i_re, tf_train, None, IMG)
check("reordered 空间 train 样本仍为 36（未删类/未丢图）", len(tr_re) == 36, len(tr_re))
two = TwoCropDataset(DATA, "train", c2i_re, tf_train)
check("TwoCrop 数据集样本数 = 36", len(two) == 36, len(two))
x, y = two[0]
check("TwoCrop 返回 (2,C,H,W)", tuple(x.shape) == (2, 3, IMG, IMG), tuple(x.shape))

# ============================================================
print("\n=== 3. 注入极小 stub 骨干，验证模型封装逻辑 ===")
import models.multi_backbone_fusion as mbf


class StubNet(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.feat = nn.Sequential(nn.Conv2d(3, ch, 3, padding=1), nn.ReLU())

    def forward(self, x):
        return self.feat(x)


mbf.BACKBONES["StubA"] = {"builder": lambda weights=None, **kw: StubNet(8),
                          "weights": None, "capture": ["feat"],
                          "map_shapes": [(8, IMG, IMG)], "feat_dim": 8}
mbf.BACKBONES["StubB"] = {"builder": lambda weights=None, **kw: StubNet(16),
                          "weights": None, "capture": ["feat"],
                          "map_shapes": [(16, IMG, IMG)], "feat_dim": 16}

from models.void_class_models import EvalMaskedFusion, SupConFusionClassifier

base_cfg = {"backbones": ["StubA", "StubB"], "fusion": "concat", "levels": "last",
            "proj_dim": 16, "pretrained": False, "freeze_strategy": "full",
            "hidden_dims": [32], "dropout_rates": [0.1], "activation": "gelu",
            "lr_scale_backbone": 1.0, "lr_scale_head": 1.0}

# ---- 方案 1/2 ----
m1 = EvalMaskedFusion(6, dict(base_cfg, eval_mask=mask, eval_mask_enabled=True))
xb = torch.randn(4, 3, IMG, IMG)
m1.train()
out_tr = m1(xb)
check("训练期不掩码（void 列不是最小值）",
      not bool((out_tr[:, 3:] == torch.finfo(out_tr.dtype).min).all()))
m1.eval()
out_ev = m1(xb)
check("推理期 void 列被压到 finfo.min",
      bool((out_ev[:, 3:] == torch.finfo(out_ev.dtype).min).all()))
check("推理期 argmax 永远落在可评测类",
      bool((out_ev.max(1)[1] < 3).all()), out_ev.max(1)[1].tolist())

val_ds = OBWXDataset(DATA, "val", c2i_full, tf_eval, None, IMG)
val_dl = DataLoader(val_ds, batch_size=8, shuffle=False)
m1.eval()
correct_mask = correct_raw = tot = 0
with torch.no_grad():
    for x, y in val_dl:
        pm = m1(x).max(1)[1]                      # forward 里已带掩码
        correct_mask += int(pm.eq(y).sum())
        # 不掩码的原始 argmax（绕过 mixin）
        logits_raw = m1.classifier(m1.fuser([b(x) for b in m1.branches]))
        correct_raw += int(logits_raw.max(1)[1].eq(y).sum())
        tot += y.size(0)
print(f"  同权重对照：不掩码 {correct_raw}/{tot}  掩码后 {correct_mask}/{tot}")
check("掩码后准确率 >= 不掩码（单调性）", correct_mask >= correct_raw)

# ---- 方案 3 ----
m3 = SupConFusionClassifier(3, dict(base_cfg, supcon_dim=32, supcon_hidden=32))
x5 = torch.randn(4, 2, 3, IMG, IMG)
labels5 = torch.tensor([0, 1, 4, 3])          # 含 void 标签 4/3
logits3, proj3 = m3(x5, labels5)
check("双视图 logits=(B,n_eval)", tuple(logits3.shape) == (4, 3), tuple(logits3.shape))
check("proj=(2B,dim)", tuple(proj3.shape) == (8, 32), tuple(proj3.shape))
check("proj 已 L2 归一化", bool(torch.allclose(proj3.norm(dim=1), torch.ones(8), atol=1e-5)))

sc = SupConLoss(temperature=0.07)
loss_sc = sc(proj3, labels5.repeat(2))
check("SupCon loss 有限且非负", bool(torch.isfinite(loss_sc)) and float(loss_sc) >= 0,
      float(loss_sc))
ce_part = torch.nn.functional.cross_entropy(logits3[labels5 < 3], labels5[labels5 < 3])
(ce_part + 0.5 * loss_sc).backward()
grads = [p.grad.abs().sum().item() for p in m3.parameters() if p.grad is not None]
check("CE+SupCon 反向有梯度且无 NaN",
      len(grads) > 0 and all(np.isfinite(g) and g > 0 for g in grads))

proj_in_head = False
for g in m3.get_param_groups():
    names = [n for n, p in m3.named_parameters() if any(p is q for q in g["params"])]
    if any(n.startswith("classifier.proj") for n in names):
        proj_in_head = (g["lr_scale"] == 1.0)
check("投影头归入 classifier 组（lr_scale=1.0，未被当成骨干）", proj_in_head)

# ============================================================
print("\n=== 4. 端到端小训练（复用真实的 train_model / train_supcon） ===")
mini_cfg = {
    "training": {"batch_size": 4, "epochs": 2, "num_workers": 0, "pin_memory": False},
    "output": {"model_save_path": os.path.join(OUT, "m"),
               "results_path": os.path.join(OUT, "r"),
               "logs_path": os.path.join(OUT, "l")},
    "loss": {"type": "ce", "label_smoothing": 0.1},
    "mixup": {"enabled": False},
    "ema": {"enabled": True, "decay": 0.999, "warmup_steps": 0},
    "tta": {"enabled": False, "scales": [1.0], "rotations": [0.0]},
    "augmentation": {}, "device": "cpu", "use_layerwise_lr": True,
    "grad_clip_norm": 1.0, "best_val_threshold": 0.1,
}
for k in ("model_save_path", "results_path", "logs_path"):
    os.makedirs(mini_cfg["output"][k], exist_ok=True)

from training.train import train_model
tr_dl = DataLoader(OBWXDataset(DATA, "train", c2i_full, tf_train, None, IMG),
                   batch_size=4, shuffle=True)
te_dl = DataLoader(OBWXDataset(DATA, "test", c2i_full, tf_eval, None, IMG),
                   batch_size=4, shuffle=False)
opt_cfg = {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-4,
           "lr_scale_backbone": 1.0, "lr_scale_head": 1.0}
torch.manual_seed(0)
m_run = EvalMaskedFusion(6, dict(base_cfg, eval_mask=mask, eval_mask_enabled=True))
res = train_model(m_run, "Scheme1", tr_dl, val_dl, te_dl, mini_cfg, opt_cfg,
                  {"type": "cosine", "T_max": 2, "eta_min": 1e-7}, None)
check("方案1 端到端训练跑通并返回指标", res is not None and "test_accuracy" in res,
      {k: round(float(res[k]), 4) for k in ("test_accuracy", "best_val_accuracy", "f1_score")})
saved = os.path.join(OUT, "m", "best_scheme1.pth")
check("best checkpoint 已保存", os.path.exists(saved))
sd = torch.load(saved, map_location="cpu", weights_only=True)
m_run.load_state_dict(sd)
check("state_dict 含 eval_mask buffer 且可完整回载", "eval_mask" in sd)

# ---- 方案 2 的类权 CE 通路 ----
from training.losses import build_criterion
crit = build_criterion({"type": "weighted", "class_weights": w.tolist(),
                        "label_smoothing": 0.1}, num_classes=6)
out_demo = torch.randn(8, 6)
y_demo = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1])
l = crit(out_demo, y_demo)
check("weighted CE 可计算且有限", bool(torch.isfinite(l)), float(l))
try:
    build_criterion({"type": "weighted", "class_weights": [1.0, 1.0]}, num_classes=6)
    bad = False
except ValueError:
    bad = True
check("类权长度不匹配时抛错（不放过静默错位）", bad)
plain = build_criterion({"type": "ce", "label_smoothing": 0.1}, num_classes=6)
check("既有 ce 分支行为未变", isinstance(plain, nn.CrossEntropyLoss)
      and plain.label_smoothing == 0.1)

# ---- 方案 3 端到端 ----
from training.train_supcon import train_supcon
tr_dl3 = DataLoader(TwoCropDataset(DATA, "train", c2i_re, tf_train),
                    batch_size=4, shuffle=True)
val_dl3 = DataLoader(OBWXDataset(DATA, "val", c2i_re, tf_eval, None, IMG),
                     batch_size=4, shuffle=False)
te_dl3 = DataLoader(OBWXDataset(DATA, "test", c2i_re, tf_eval, None, IMG),
                    batch_size=4, shuffle=False)
torch.manual_seed(0)
m3run = SupConFusionClassifier(3, dict(base_cfg, supcon_dim=32, supcon_hidden=32))
res3 = train_supcon(m3run, "Scheme3", tr_dl3, val_dl3, te_dl3, mini_cfg, opt_cfg,
                    {"type": "cosine", "T_max": 2, "eta_min": 1e-7}, None,
                    supcon_temperature=0.07, supcon_weight=0.5)
check("方案3 端到端训练跑通并返回指标", res3 is not None and "test_accuracy" in res3,
      {k: round(float(res3[k]), 4) for k in ("test_accuracy", "best_val_accuracy", "f1_score")})
check("两个训练器返回字段完全一致", set(res) == set(res3), sorted(set(res) ^ set(res3)))

print("\n===== SUMMARY =====")
fails = [n for n, ok in OK if not ok]
print(f"total={len(OK)} pass={len(OK)-len(fails)} fail={len(fails)}")
for n in fails:
    print("  FAILED:", n)
sys.exit(1 if fails else 0)
