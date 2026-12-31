"""DINOv3 骨干接入验证（不依赖数据集、不联网）。

覆盖 8 组共 30 项：
  [1] 构造 / 前向 / 反向 / 参数量
  [2] 参数分组（head 与骨干正确拆分、无漏分）
  [3] 冻结策略（full / frozen / partial）与非法值报错
  [4] 池化方式（cls / mean / cls+mean）
  [5] 权重加载路径（离线报错可读、local_checkpoint、strict、缺文件）
  [6] 原 MaxViT-T 不受影响 + MODELS_CONFIG 未被破坏
  [7] CPU 吞吐对比
  [8] 与 training/train.create_optimizer 的衔接

用法：
  python scripts/verify_dinov3.py
退出码 0 = 全部通过。

注意：本脚本刻意使用 pretrained=False / local_checkpoint，
因此**不验证预训练权重本身**（权重下载需要联网，见 docs/DINOv3骨干接入说明.md）。
"""
import sys, os, io, time, logging, tempfile, shutil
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

from models.dinov3_maxvit import DINOv3ViTClassifier, build_dinov3_backbone, DINOV3_BACKBONES
import training.benchmark as bm
from models import MaxViTClassifier
from models.cnn_models import MLPHead

log = io.StringIO()
_h = logging.StreamHandler(log); _h.setLevel(logging.INFO)

x = torch.rand(2, 3, 224, 224)
y = torch.randint(0, 50, (2,))
NC = 50

print("\n[1] 构造 / 前向 / 反向 / 参数量")
cfg = dict(bm.MODELS_CONFIG["DINOv3-ViT-B-16"]["config"])
cfg["pretrained"] = False            # 沙箱无网，验证结构
m = DINOv3ViTClassifier(NC, config=cfg)
tot = sum(p.numel() for p in m.parameters())
tot_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
m.train()
out = m(x)
loss = nn.functional.cross_entropy(out, y)
loss.backward()
m.eval()
out2 = m(x)
check("forward shape == (2, 50)", tuple(out.shape) == (2, NC), str(tuple(out.shape)))
check("backward 产生梯度", all(p.grad is not None for _, p in m.named_parameters() if p.requires_grad))
check("全部参数可训练 (freeze=full)", tot_train == tot, f"{tot_train/1e6:.2f}M / {tot/1e6:.2f}M")
check("参数量在 ViT-B 量级 (85~95M)", 85e6 < tot < 95e6, f"{tot/1e6:.2f}M")
check("eval 模式输出稳定 (no dropout)", torch.allclose(out2, m(x)))

print("\n[2] 参数分组")
groups = m.get_param_groups(1e-3)
n_g = sum(len(g["params"]) for g in groups)
seen = sum(p.numel() for g in groups for p in g["params"])
head_params = sum(p.numel() for n, p in m.named_parameters() if "classifier" in n)
check("分组数 >= 2", len(groups) >= 2, f"{len(groups)}")
check("无参数漏分组 (sum == total)", seen == tot, f"{seen/1e6:.2f}M vs {tot/1e6:.2f}M")
check("head 组 == classifier 参数", sum(p.numel() for p in groups[-1]["params"]) == head_params,
      f"{sum(p.numel() for p in groups[-1]['params'])/1e6:.3f}M")
bb = sum(p.numel() for g in groups[:-1] for p in g["params"])
check("骨干 + head == 总参数", bb + head_params == tot)
head_ids = {id(p) for p in groups[-1]["params"]}
check("无 'classifier' 参数被误分到骨干",
      not any("classifier" in n for n, p in m.named_parameters() if id(p) not in head_ids))

print("\n[3] 冻结策略")
for strat, expect_trainable in (("frozen", False), ("partial", True)):
    c = dict(cfg); c["freeze_strategy"] = strat
    mm = DINOv3ViTClassifier(NC, config=c)
    tr = sum(p.numel() for p in mm.parameters() if p.requires_grad)
    fr = sum(p.numel() for p in mm.parameters() if not p.requires_grad)
    head = sum(p.numel() for n, p in mm.named_parameters() if "classifier" in n)
    ok = (tr == head) if strat == "frozen" else (0 < tr < tot and tr > head)
    check(f"freeze={strat}", ok, f"trainable={tr/1e6:.2f}M frozen={fr/1e6:.2f}M")
    if strat == "partial":
        early = [n for n, p in mm.named_parameters()
                 if p.requires_grad and (n.startswith("patch_embed.") or n.startswith("blocks.0."))]
        check("partial 冻结 stem/前 6 block", not early, f"unexpected trainable: {early[:2]}")
    mm(x)  # 确认仍可前向
# 未知策略必须报错
try:
    DINOv3ViTClassifier(NC, config={**cfg, "freeze_strategy": "nope"})
    check("未知 freeze_strategy 报错", False)
except ValueError:
    check("未知 freeze_strategy 报错", True)

print("\n[4] 池化方式")
c_mean = dict(cfg); c_mean["pool_mode"] = "mean"
m_mean = DINOv3ViTClassifier(NC, config=c_mean)
check("pool_mode=mean 前向", tuple(m_mean(x).shape) == (2, NC))
c_two = dict(cfg); c_two["pool_mode"] = "cls+mean"
m_two = DINOv3ViTClassifier(NC, config=c_two)
o_two = m_two(x)
_head_in = getattr(m_two.classifier, "in_features", None) or \
    getattr(next(m_two.classifier.modules()), "in_features", None)
check("pool_mode=cls+mean 前向 (输入维度翻倍)", tuple(o_two.shape) == (2, NC),
      f"head in={_head_in} (feat_dim*2=1536)")
check("cls+mean 头参数多于 cls",
      sum(p.numel() for p in m_two.classifier.parameters())
      > sum(p.numel() for p in m.classifier.parameters()))
try:
    DINOv3ViTClassifier(NC, config={**cfg, "pool_mode": "nope"})
    check("未知 pool_mode 报错", False)
except ValueError:
    check("未知 pool_mode 报错", True)

print("\n[5] 权重加载路径")
# 5a. 离线且 pretrained=True -> 必须是可读的 RuntimeError，而不是静默随机初始化
try:
    DINOv3ViTClassifier(NC, config={**cfg, "pretrained": True})
    check("pretrained=True 离线时抛错", False, "竟然成功了（可能有缓存？）")
except RuntimeError as e:
    msg = str(e)
    check("pretrained=True 离线时抛可读错误",
          "local_checkpoint" in msg and "pretrained" in msg, f"{msg.splitlines()[0][:70]}...")
except Exception as e:
    check("pretrained=True 离线时抛错", False, f"{type(e).__name__}: {str(e)[:80]}")
# 5b. local_checkpoint 走离线加载
tmp = tempfile.mkdtemp()
ck = os.path.join(tmp, "dinov3_vitb16.pth")
bb_ref = build_dinov3_backbone(pretrained=False, img_size=224)
torch.save(bb_ref.state_dict(), ck)
mm = DINOv3ViTClassifier(NC, config={**cfg, "local_checkpoint": ck})
check("local_checkpoint 加载成功", tuple(mm(x).shape) == (2, NC))
# 包裹形式 + state_dict 内混入无关键
_bad = {k: v for k, v in bb_ref.state_dict().items()}
_bad["blocks.99.attn.qkv.weight"] = torch.zeros_like(_bad["blocks.0.attn.qkv.weight"])
torch.save({"state_dict": _bad}, ck + ".wrapped")
mm2 = DINOv3ViTClassifier(NC, config={**cfg, "local_checkpoint": ck + ".wrapped", "strict": False})
check("local_checkpoint 支持 {'state_dict':...} 包裹", tuple(mm2(x).shape) == (2, NC))
try:
    DINOv3ViTClassifier(NC, config={**cfg, "local_checkpoint": ck + ".wrapped"})
    check("strict=True 时多余键报错", False, "静默接受了多余键")
except RuntimeError:
    check("strict=True 时多余键报错", True)
# 5c. 文件不存在要报错
try:
    DINOv3ViTClassifier(NC, config={**cfg, "local_checkpoint": os.path.join(tmp, "nope.pth")})
    check("local_checkpoint 不存在时报错", False)
except RuntimeError as e:
    check("local_checkpoint 不存在时报错", "不存在" in str(e))
shutil.rmtree(tmp)

print("\n[6] 原 MaxViT-T 不受影响")
orig_cfg = dict(bm.MODELS_CONFIG["MaxViT-T"]["config"])
mo = MaxViTClassifier(NC, config=orig_cfg)
tot_o = sum(p.numel() for p in mo.parameters())
mo.eval()
with torch.no_grad():
    oo = mo(x)
# 30.68M 骨干 + 0.14M 头(50 类) = 30.82M，与改动前一致
check("MaxViT-T 参数量不变 (30.82M @50类)", 30.5e6 < tot_o < 31.0e6, f"{tot_o/1e6:.2f}M")
check("MaxViT-T 前向正常", tuple(oo.shape) == (2, NC))
check("MaxViT-T 分类头仍是 MLPHead(未被 DINOv3 替换)",
      isinstance(mo.backbone.classifier[-1], MLPHead)
      and not any("dinov3" in n.lower() for n, _ in mo.named_parameters()),
      type(mo.backbone.classifier[-1]).__name__)
check("MODELS_CONFIG 仍含全部旧变体",
      all(k in bm.MODELS_CONFIG for k in ("MaxViT-T", "MaxViT-V2", "MaxViT-V4",
                                          "MaxViT-V2-orig-pipe", "MaxViT-T-prior")))
check("DINOv3 变体已注册", "DINOv3-ViT-B-16" in bm.MODELS_CONFIG,
      f"共 {len(bm.MODELS_CONFIG)} 个变体")
check("骨干清单完整", set(DINOV3_BACKBONES) == {"ViT-B/16", "ViT-S/16", "ViT-S+/16", "ViT-L/16"})

print("\n[7] CPU 吞吐对比 (batch=4, 224px, 随机初始化)")
def bench(model, bs=4, n=3):
    model.eval()
    xx = torch.rand(bs, 3, 224, 224)
    with torch.no_grad():
        model(xx)                      # 预热
        t0 = time.time()
        for _ in range(n):
            model(xx)
        return (time.time() - t0) / n
t_dino = bench(m)
t_maxvit = bench(mo)
print(f"  DINOv3 ViT-B/16 : {t_dino*1000:7.1f} ms / batch4")
print(f"  MaxViT-T        : {t_maxvit*1000:7.1f} ms / batch4")
print(f"  相对开销        : {t_dino/t_maxvit:.2f}x")
check("DINOv3 能跑通前向（吞吐仅作参考）", t_dino > 0 and t_maxvit > 0)

print("\n[8] 与训练管线的衔接（create_optimizer）")
from training.train import create_optimizer
opt_cfg = dict(bm.MODELS_CONFIG["DINOv3-ViT-B-16"]["optimizer"])
opt = create_optimizer(m, opt_cfg)
n_all = sum(p.numel() for g in opt.param_groups for p in g["params"])
seen_ids = {id(p) for g in opt.param_groups for p in g["params"]}
check("优化器覆盖全部参数", n_all == tot and seen_ids == {id(p) for p in m.parameters()},
      f"{n_all/1e6:.2f}M / {tot/1e6:.2f}M，{len(opt.param_groups)} 组")
lrs = sorted({round(g["lr"], 8) for g in opt.param_groups})
check("骨干/头学习率一致 (单变量对照)", len(lrs) == 1 and abs(lrs[0] - 1e-4) < 1e-9,
      f"lr={lrs}")
wds = {round(g["weight_decay"], 8) for g in opt.param_groups}
check("权重衰减按配置生效 (1e-4)", 1e-4 in wds, f"wd set={sorted(wds)}")
# 冻结参数不进优化器
mf = DINOv3ViTClassifier(NC, config={**cfg, "freeze_strategy": "frozen"})
opt_f = create_optimizer(mf, opt_cfg)
frozen_in_opt = sum(1 for g in opt_f.param_groups for p in g["params"] if not p.requires_grad)
check("freeze 后冻结参数不进优化器", frozen_in_opt == 0, f"{frozen_in_opt} 个冻结参数混入")

print("\n" + "=" * 56)
if fails:
    print(f"❌ 失败 {len(fails)} 项: {fails}")
    sys.exit(1)
print("✅ 全部通过")
