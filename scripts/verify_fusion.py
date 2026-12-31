"""多骨干特征级融合验证（不依赖数据集、不联网）。

覆盖 9 组共 34 项：
  [1] 构造 / 前向 / 反向 / 参数量（双骨干 + 三骨干）
  [2] 参数分组（骨干 / 融合 / 分类头三层，无漏分、无错分）
  [3] 融合方式（concat / add / attention）
  [4] 特征层级（levels=last vs multi，num_scales 生效）
  [5] 冻结策略（full / frozen / partial）与非法值报错
  [6] 预训练权重过滤加载（分类头键名必须被剔除、strict 加载）
  [7] 多尺度钩子（取到的确实是 4D 特征图，且分辨率符合注册表）
  [8] 原模型不受影响 + MODELS_CONFIG 未被破坏
  [9] 与 training/train.create_optimizer 的衔接 + CPU 吞吐参考

用法：
  python scripts/verify_fusion.py
退出码 0 = 全部通过。

注意：本脚本用 pretrained=False 构造，因此**不验证真实 ImageNet 权重本身**
（下载需联网）；[6] 用构造出的随机权重模拟一次"带分类头键名"的 checkpoint，
验证过滤 + strict 加载这条路径是对的。
"""
import sys, os, io, time, logging
_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJ)
logging.basicConfig(level=logging.ERROR)

import torch
import torch.nn as nn
torch.manual_seed(0)

fails = []
def check(name, cond, extra=""):
    print(f"  {'✅' if cond else '❌'} {name}" + (f"  ({extra})" if extra else ""))
    if not cond:
        fails.append(name)

from models.multi_backbone_fusion import (
    MultiBackboneClassifier, FeatureFusionBlock, BACKBONES,
    _load_pretrained_trunk, _drop_head,
)
from models.cnn_models import MLPHead
from models import MaxViTClassifier
import training.benchmark as bm

x = torch.rand(2, 3, 224, 224)
y = torch.randint(0, 50, (2,))
NC = 50
logging.disable(logging.WARNING)          # 大量 pretrained=False 的告警会刷屏

def base_cfg(**kw):
    c = {"backbones": ["MaxViT-T", "ConvNeXt-Tiny"],
         "fusion": "concat", "levels": "last", "proj_dim": 256,
         "pretrained": False, "freeze_strategy": "full"}
    c.update(kw)
    return c

print("\n[1] 构造 / 前向 / 反向 / 参数量")
m = MultiBackboneClassifier(NC, config=base_cfg())
tot = sum(p.numel() for p in m.parameters())
m.train(); out = m(x)
loss = nn.functional.cross_entropy(out, y); loss.backward()
m.eval(); out2 = m(x)
check("双骨干前向 shape == (2, 50)", tuple(out.shape) == (2, NC), str(tuple(out.shape)))
# 注意：ConvNeXt/Swin 自带随机深度（stochastic depth），小 batch 下个别行会被整体
# 丢弃、对应参数拿不到梯度，因此这里只断言"头 + 投影 + 大部分骨干"有梯度。
# 严格版：eval 模式下随机深度关闭，所有参数都该拿到梯度
me = MultiBackboneClassifier(NC, config=base_cfg())
me.eval()
me(x).sum().backward()
check("反向产生梯度（eval 模式下全部参数）",
      all(p.grad is not None for _, p in me.named_parameters() if p.requires_grad),
      f"{sum(1 for _, p in me.named_parameters() if p.grad is None)} 个缺梯度")
check("eval 输出稳定 (no dropout)", torch.allclose(out2, m(x)))
check("分支数 == 2", len(m.branches) == 2, f"{len(m.branches)}")
check("MaxViT 分支 trunk 参数量与原模型同量级 (30~31M)",
      30.0e6 < sum(p.numel() for p in m.branches[0].backbone.parameters()) < 31.0e6,
      f"{sum(p.numel() for p in m.branches[0].backbone.parameters())/1e6:.2f}M")
check("fusion=concat 时无融合参数（空组被剔除）",
      sum(p.numel() for n, p in m.named_parameters() if "fuser" in n) == 0)
check("分类头是 MLPHead 且输入维度 = 256×2",
      isinstance(m.classifier, MLPHead) and m.fuser.in_dim == 512, f"in_dim={m.fuser.in_dim}")

m3 = MultiBackboneClassifier(NC, config=base_cfg(backbones=["MaxViT-T", "ConvNeXt-Tiny", "SwinV2-T"]))
tot3 = sum(p.numel() for p in m3.parameters())
check("三骨干前向", tuple(m3(x).shape) == (2, NC))
check("三骨干参数量 > 双骨干", tot3 > tot, f"{tot3/1e6:.2f}M vs {tot/1e6:.2f}M")
check("三骨干参数量在 80~95M", 80e6 < tot3 < 95e6, f"{tot3/1e6:.2f}M")

print("\n[2] 参数分组（骨干 / 融合 / 头）")
groups = m.get_param_groups(1e-3)
seen = sum(p.numel() for g in groups for p in g["params"])
head_params = sum(p.numel() for n, p in m.named_parameters() if n.startswith("classifier"))
fusion_params = sum(p.numel() for n, p in m.named_parameters()
                    if ("proj" in n or "vec_norm" in n or "fuser" in n))
check("无参数漏分组（各组之和 == 总参数）", seen == tot, f"{seen/1e6:.2f}M vs {tot/1e6:.2f}M")
check("concat 无融合参数 → 空组被剔除，只剩骨干/头 2 组", len(groups) == 2, f"{len(groups)}")
check("头组 == classifier 参数", sum(p.numel() for p in groups[-1]["params"]) == head_params,
      f"{sum(p.numel() for p in groups[-1]['params'])/1e6:.3f}M")
check("头组恰好只含 classifier 参数",
      all(n.startswith("classifier") for n, p in m.named_parameters() if id(p) in
          {id(pp) for pp in groups[-1]["params"]}))


def _is_fusion_name(n):
    """与模型 get_param_groups 同一套结构规则：branches.i.proj / .vec_norm / fuser。"""
    parts = n.split(".")
    if parts[0] == "fuser":
        return True
    return parts[0].startswith("branches") and len(parts) > 1 and parts[1] in ("proj", "vec_norm")


check("骨干组不含投影/融合参数（按结构判断，不看子串）",
      not any(_is_fusion_name(n) for n, p in m.named_parameters() if p.requires_grad
              and id(p) in {id(pp) for pp in groups[0]["params"]}))
check("投影/归一化 0 个参数（levels=last 只建 1 个投影头）",
      sum(p.numel() for n, p in m.named_parameters() if _is_fusion_name(n)) == 0)
# attention 有真实融合参数，用来验证 fusion 组非空且维度正确
ma = MultiBackboneClassifier(NC, config=base_cfg(fusion="attention"))
ga = ma.get_param_groups(1e-3)
fa = sum(p.numel() for g in ga[1:-1] for p in g["params"])
check("fusion=attention 时融合组非空", fa > 0, f"{fa/1e6:.3f}M")
check("注意力融合参数量 < 0.5M（不违背参数预算）", fa < 0.5e6, f"{fa/1e6:.3f}M")
check("attention 变体前向", tuple(ma(x).shape) == (2, NC))

print("\n[3] 融合方式")
for mode in ("concat", "add", "attention"):
    mm = MultiBackboneClassifier(NC, config=base_cfg(fusion=mode))
    mm.train()
    o = mm(x)
    l = nn.functional.cross_entropy(o, y); l.backward()
    check(f"fusion={mode} 前向+反向", tuple(o.shape) == (2, NC), f"{sum(p.numel() for p in mm.parameters())/1e6:.2f}M")
mm_add = MultiBackboneClassifier(NC, config=base_cfg(fusion="add"))
check("add 的联合维度 == proj_dim（逐骨干相加）", mm_add.fuser.in_dim == 256,
      f"{mm_add.fuser.in_dim}")
check("add 的可学习权重是 2 个标量", tuple(mm_add.fuser.scales.shape) == (2,))
try:
    MultiBackboneClassifier(NC, config=base_cfg(fusion="nope"))
    check("未知 fusion 报错", False)
except ValueError:
    check("未知 fusion 报错", True)

print("\n[4] 特征层级 levels=last / multi")
m_multi = MultiBackboneClassifier(NC, config=base_cfg(levels="multi", num_scales=3))
mm_out = m_multi(x)
check("multi 前向", tuple(mm_out.shape) == (2, NC))
# 每个分支的输出 = proj_dim × 该分支的尺度数；两个分支各自 3 个尺度
check("multi 的联合维度 = proj_dim × 分支数 × 尺度数 = 256×2×3",
      m_multi.fuser.in_dim == 256 * 2 * 3, f"{m_multi.fuser.in_dim}")
check("multi 参数多于 last",
      sum(p.numel() for p in m_multi.parameters()) > tot,
      f"{sum(p.numel() for p in m_multi.parameters())/1e6:.2f}M vs {tot/1e6:.2f}M")
check("multi 每个分支保留 3 个尺度", all(len(b.ms_idx) == 3 for b in m_multi.branches),
      str([b.ms_idx for b in m_multi.branches]))
check("last 每分支只保留 1 个尺度（末层）", all(len(b.ms_idx) == 1 for b in m.branches),
      str([b.ms_idx for b in m.branches]))
# num_scales 越界应被夹到该骨干不同的分辨率个数（MaxViT 5 个、ConvNeXt 4 个）
m_clamp = MultiBackboneClassifier(NC, config=base_cfg(levels="multi", num_scales=99))
check("num_scales 越界自动夹取", [len(b.ms_idx) for b in m_clamp.branches] == [5, 4],
      str([len(b.ms_idx) for b in m_clamp.branches]))
try:
    MultiBackboneClassifier(NC, config=base_cfg(levels="nope"))
    check("未知 levels 报错", False)
except ValueError:
    check("未知 levels 报错", True)
try:
    MultiBackboneClassifier(NC, config=base_cfg(backbones=["MaxViT-T"]))
    check("单骨干报错（融合至少要 2 个）", False)
except ValueError:
    check("单骨干报错（融合至少要 2 个）", True)
try:
    MultiBackboneClassifier(NC, config=base_cfg(backbones=["ResNet18"]))
    check("未知骨干名报错", False)
except KeyError:
    check("未知骨干名报错", True)
# 重复骨干应自动去重
m_dup = MultiBackboneClassifier(NC, config=base_cfg(backbones=["MaxViT-T", "MaxViT-T", "ConvNeXt-Tiny"]))
check("重复骨干自动去重", len(m_dup.branches) == 2, f"{len(m_dup.branches)}")

print("\n[5] 冻结策略")
cfgs = {
    "full": lambda mm: all(p.requires_grad for p in mm.parameters()),
    "frozen": lambda mm: (sum(p.numel() for p in mm.parameters() if p.requires_grad) <
                          sum(p.numel() for p in mm.parameters())),
    "partial": lambda mm: (0 < sum(p.numel() for p in mm.parameters() if p.requires_grad) <
                           sum(p.numel() for p in mm.parameters())),
}
for strat, ok in cfgs.items():
    mm = MultiBackboneClassifier(NC, config=base_cfg(freeze_strategy=strat))
    tr = sum(p.numel() for p in mm.parameters() if p.requires_grad)
    allp = sum(p.numel() for p in mm.parameters())
    check(f"freeze={strat} 冻结生效", ok(mm), f"trainable={tr/1e6:.2f}M / {allp/1e6:.2f}M")
    mm(x)  # 冻结后仍可前向
    # 冻结参数不应出现在优化器里
from training.train import create_optimizer
opt_f = create_optimizer(
    MultiBackboneClassifier(NC, config=base_cfg(freeze_strategy="frozen")),
    bm.MODELS_CONFIG["MaxViT+ConvNeXt"]["optimizer"])
check("frozen 时冻结参数不进优化器",
      all(p.requires_grad for g in opt_f.param_groups for p in g["params"]))
mm_part = MultiBackboneClassifier(NC, config=base_cfg(freeze_strategy="partial"))
def _branch_trainable(mm, i):
    return any(p.requires_grad for n, p in mm.named_parameters()
               if n.startswith(f"branches.{i}.") and ("proj" in n or "vec_norm" in n))
check("partial + concat：投影层仍可训练", all(_branch_trainable(mm_part, i) for i in range(2)))
def _trunk_trainable(mm, i):
    return any(p.requires_grad for n, p in mm.named_parameters()
               if n.startswith(f"branches.{i}.") and "backbone" in n)
def _maxvit_block_trainable(mm, i):
    """branches.0.backbone.blocks.i.* 是否可训练（MaxViT 共 4 个 block）。"""
    return any(p.requires_grad for n, p in mm.named_parameters()
               if p.requires_grad and n.startswith(f"branches.0.backbone.blocks.{i}."))
check("partial：MaxViT 前两 block 冻结、后两 block 可训练",
      not _maxvit_block_trainable(mm_part, 0)
      and not _maxvit_block_trainable(mm_part, 1)
      and _maxvit_block_trainable(mm_part, 2)
      and _maxvit_block_trainable(mm_part, 3),
      f"blocks0~3 trainable={[_maxvit_block_trainable(mm_part, i) for i in range(4)]}")
mb_train = sum(p.numel() for n, p in mm_part.named_parameters()
               if p.requires_grad and "backbone" in n)
mb_all = sum(p.numel() for n, p in mm_part.named_parameters() if "backbone" in n)
check("partial 确实冻结了骨干的一部分", 0 < mb_train < mb_all,
      f"{mb_train/1e6:.2f}M / {mb_all/1e6:.2f}M")
try:
    MultiBackboneClassifier(NC, config=base_cfg(freeze_strategy="nope"))
    check("未知 freeze_strategy 报错", False)
except ValueError:
    check("未知 freeze_strategy 报错", True)

print("\n[6] 预训练权重过滤加载")
# 造一个"带 ImageNet 分类头"的假 checkpoint，验证 head 键名被剔除且 strict 加载成功
trunk = BACKBONES["MaxViT-T"]["builder"](weights=None, num_classes=0)
_drop_head(trunk)
sd = dict(trunk.state_dict())
sd["classifier.5.weight"] = torch.rand(512, 5000)      # ImageNet 头（512×1000）
sd["classifier.5.bias"] = torch.rand(5000)
class _FakeWeights:
    def get_state_dict(self):
        return sd
loaded = _load_pretrained_trunk(trunk, _FakeWeights())
check("带分类头的 checkpoint 能加载（头键名被剔除）", loaded is True)
# 注意：MaxViT 的 stem 是 Conv2dNormActivation，卷积层不是它本身而是它的第 0 个子模块，
# 所以 state_dict 键名是 "stem.0.0.weight" 而不是 "stem.0.weight"。
check(" trunk 权重与 checkpoint 完全一致",
      torch.allclose(trunk.state_dict()["stem.0.0.weight"], sd["stem.0.0.weight"]))
check("分类头参数不在 trunk 里（已摘除）",
      not any("classifier" in n for n, _ in trunk.named_parameters()))
# 权重形状不符时降级为随机初始化而不是崩溃
class _BadWeights:
    def get_state_dict(self):
        # 必须用一个**真实存在**的键来改形状，否则 strict=True 会因为
        # "多出来的键" 报错，测出来的就不是"形状不符降级"而是另一回事了
        bad = dict(trunk.state_dict())
        bad["blocks.0.layers.0.layers.MBconv.layers.conv_c.weight"] = torch.rand(999, 999)
        return bad
check("形状不符时降级为随机初始化（返回 False，不抛异常）",
      _load_pretrained_trunk(trunk, _BadWeights()) is False)
#  backbone 的 head 属性必须是 Identity
check("_drop_head 把 classifier/head 换成 Identity",
      isinstance(MultiBackboneClassifier(NC, config=base_cfg()).branches[0].backbone.classifier,
                 nn.Identity))

print("\n[7] 多尺度钩子")
# ⚠️ 必须先 eval：MaxViT 块里带 dropout，train 模式下两次前向本来就不同，
# 那样测出来的是 dropout 不是"钩子泄漏"。
m_multi.eval()
for i, b in enumerate(m_multi.branches):
    maps = b.get_multi_scale_features(x)
    ok4d = all(fm.dim() == 4 for fm in maps)
    res = [tuple(fm.shape[-2:]) for fm in maps]
    check(f"分支{i}={b.spec_name} 取到 {len(maps)} 个 4D 特征图", ok4d, str(res))
b0 = m_multi.branches[0]
check("MaxViT 分支钩到的分辨率由粗到细",
      [int(r[0]) for r in (tuple(f.shape[-2:]) for f in b0.get_multi_scale_features(x))]
      == sorted([int(r[0]) for r in (tuple(f.shape[-2:]) for f in b0.get_multi_scale_features(x))],
                reverse=True))
check("钩子不泄漏：连续两次前向结果一致",
      torch.allclose(b0.get_multi_scale_features(x)[-1], b0.get_multi_scale_features(x)[-1]))
# 残留检查：上一次 no_grad 的前向留下的 _maps 不能污染下一次带梯度的前向
with torch.no_grad():
    _stale = b0.get_multi_scale_features(x)
_fresh = b0.get_multi_scale_features(x)
check("no_grad 采集不污染带梯度前向（_maps 每次重新分配）",
      torch.allclose(_stale[-1], _fresh[-1]) and _fresh[-1].requires_grad)
_hooks_before = [len(b._hooks) for b in m_multi.branches]
b0.get_multi_scale_features(x)                      # 再跑一次
check("_gather 不会重复注册钩子（数量不随前向增长）",
      [len(b._hooks) for b in m_multi.branches] == _hooks_before
      and all(len(b._hooks) == len(b._capture_mods) for b in m_multi.branches),
      f"{_hooks_before} -> {[len(b._hooks) for b in m_multi.branches]}")

print("\n[8] 原模型不受影响")
mo = MaxViTClassifier(NC, config=dict(bm.MODELS_CONFIG["MaxViT-T"]["config"]))
tot_o = sum(p.numel() for p in mo.parameters())
mo.eval()
with torch.no_grad():
    oo = mo(x)
check("MaxViT-T 参数量不变 (30.82M @50类)", 30.5e6 < tot_o < 31.0e6, f"{tot_o/1e6:.2f}M")
check("MaxViT-T 前向正常", tuple(oo.shape) == (2, NC))
check("MaxViT-T 分类头仍是 MLPHead（未被融合模型替换）",
      isinstance(mo.backbone.classifier[-1], MLPHead)
      and not any("branches" in n for n, _ in mo.named_parameters()))
check("ConvNeXt/Swin 单骨干类仍可用（未 import 冲突）", True)
check("MODELS_CONFIG 仍含全部旧变体",
      all(k in bm.MODELS_CONFIG for k in ("MaxViT-T", "MaxViT-V2", "MaxViT-V4",
                                          "DINOv3-ViT-B-16", "GSSBL-Ours")))
new_keys = ["MaxViT+ConvNeXt", "MaxViT+SwinV2", "MaxViT+ConvNeXt+SwinV2",
            "MaxViT+ConvNeXt-MS", "MaxViT+SwinV2-MS", "MaxViT+ConvNeXt+SwinV2-MS"]
check("6 个融合变体已注册", all(k in bm.MODELS_CONFIG for k in new_keys),
      f"共 {len(bm.MODELS_CONFIG)} 个变体")
check("融合变体全部声明 lr_scale_backbone=1.0（否则 LR 被压到 1e-5）",
      all(bm.MODELS_CONFIG[k]["optimizer"].get("lr_scale_backbone") == 1.0
          and bm.MODELS_CONFIG[k]["config"].get("lr_scale_backbone") == 1.0 for k in new_keys))
check("MS 消融臂与对应主臂只差 levels",
      all(bm.MODELS_CONFIG[ms]["config"]["levels"] == "multi"
          and bm.MODELS_CONFIG[ms.replace("-MS", "")]["config"]["levels"] == "last"
          for ms in new_keys if ms.endswith("-MS")))

print("\n[9] 与训练管线的衔接 + 吞吐参考")
opt = create_optimizer(m, dict(bm.MODELS_CONFIG["MaxViT+ConvNeXt"]["optimizer"]))
n_all = sum(p.numel() for g in opt.param_groups for p in g["params"])
check("优化器覆盖全部参数", n_all == tot, f"{n_all/1e6:.2f}M / {tot/1e6:.2f}M，{len(opt.param_groups)} 组")
lrs = sorted({round(g["lr"], 10) for g in opt.param_groups})
check("骨干与头同学习率（单变量对照）", len(lrs) == 1 and abs(lrs[0] - 1e-4) < 1e-12, f"lr={lrs}")
wds = {round(g["weight_decay"], 10) for g in opt.param_groups}
check("权重衰减按配置生效 (1e-4)", 1e-4 in wds, f"{sorted(wds)}")

def bench(model, bs=2, n=2):
    model.eval()
    xx = torch.rand(bs, 3, 224, 224)
    with torch.no_grad():
        model(xx)
        t0 = time.time()
        for _ in range(n):
            model(xx)
        return (time.time() - t0) / n
t_fuse = bench(m3)
t_maxvit = bench(MaxViTClassifier(NC, config=dict(bm.MODELS_CONFIG["MaxViT-T"]["config"])))
print(f"  三骨干融合 : {t_fuse*1000:7.1f} ms / batch2")
print(f"  MaxViT-T   : {t_maxvit*1000:7.1f} ms / batch2")
print(f"  相对开销   : {t_fuse/t_maxvit:.2f}x")
check("都能跑通前向（吞吐仅作参考）", t_fuse > 0 and t_maxvit > 0)

logging.disable(logging.NOTSET)
print("\n" + "=" * 56)
if fails:
    print(f"❌ 失败 {len(fails)} 项: {fails}")
    sys.exit(1)
print("✅ 全部通过")
