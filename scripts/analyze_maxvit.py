"""
MaxViT-T 结构实测脚本（只依赖 torch / torchvision / timm，不需要数据）

用途：给改进方案文档提供可核查的硬数据——
    1. torchvision maxvit_t 各 stage 的输出分辨率 / 通道数 / 参数量 / 相对占比
    2. 原生 classifier 的完整结构（定位 Tanh 瓶颈）
    3. MaxViT-T 与 MaxViT-V2 的参数量、前向 FLOPs（近似）、CPU 单张推理耗时
    4. Block 内部结构（MBConv / WindowAttention / GridAttention 的顺序）

用法：
    python scripts/analyze_maxvit.py
"""

import time
from typing import List, Tuple

import torch
import torch.nn as nn
from torchvision import models as tv_models


def human(n: int) -> str:
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.2f}K"
    return str(n)


@torch.no_grad()
def flops_counter_hook(module, inp, out):
    """统计 Conv2d / Linear 的乘加数（MACs），注意按 groups 归一（深度卷积）。"""
    if isinstance(module, nn.Conv2d):
        kh, kw = module.kernel_size
        oh, ow = out.shape[-2:]
        # 深度/分组卷积：每个输出通道只连接 in_channels/groups 个输入通道
        macs = (module.in_channels / module.groups) * module.out_channels * kh * kw * oh * ow
        module.__flops__ += macs
    elif isinstance(module, nn.Linear):
        module.__flops__ += inp[0].numel() * module.out_features


def measure(model: nn.Module, size: int, warmup: int = 1, iters: int = 3):
    """返回 (params, trainable_params, gmacs, cpu_ms)。单张 1×3×size×size 输入。"""
    for m in model.modules():
        m.__flops__ = 0

    x = torch.zeros(1, 3, size, size)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):          # warmup 不计入 FLOPs
            model(x)
        for m in model.modules():
            m.__flops__ = 0
        handles = []
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                handles.append(m.register_forward_hook(flops_counter_hook))
        model(x)                          # 只统计这一次前向
        for h in handles:
            h.remove()

        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        dt = (time.perf_counter() - t0) / iters

    total_macs = sum(getattr(m, "__flops__", 0) for m in model.modules())
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return params, trainable, total_macs / 1e9, dt * 1000.0


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ------------------------------------------------------------
# 1. torchvision maxvit_t 的层级结构
# ------------------------------------------------------------
section("1. torchvision maxvit_t —— stem / stages 实测")

backbone = tv_models.maxvit_t(weights=None)
print(f"顶层属性: {[n for n, _ in backbone.named_children()]}")

stem = backbone.stem
print(f"\nstem = {stem}")

stage_dims: List[int] = []
resolutions: List[Tuple[int, int]] = []
x = torch.zeros(1, 3, 224, 224)
with torch.no_grad():
    h = stem(x)
    print(f"  stem 输出: {tuple(h.shape)}")
    for i, block in enumerate(backbone.blocks):
        n_before = sum(p.numel() for p in block.parameters())
        layers = [type(l).__name__ for l in block.layers] \
            if hasattr(block, "layers") else [type(m).__name__ for m in block]
        h = block(h)
        stage_dims.append(int(h.shape[1]))
        resolutions.append((int(h.shape[2]), int(h.shape[3])))
        print(f"  blocks[{i}] ({type(block).__name__}): "
              f"out={tuple(h.shape)}  参数={human(n_before):>8}  子层={layers}")

print(f"\n各 stage 通道数: {stage_dims}")
print(f"各 stage 分辨率: {resolutions}")

# 单个 block 的内部结构（取最后一个，看 MBConv / attention 顺序）
last_block = backbone.blocks[-1]
print(f"\nblocks[-1] 内部模块:")
for n, m in last_block.named_children():
    if n == "layers":
        for i, layer in enumerate(m):
            sub = [type(s).__name__ for s in layer.modules()][1:6]
            print(f"    layers[{i}]: {type(layer).__name__:>18}  内部={sub}")
    else:
        print(f"    {n}: {type(m).__name__}")

# ------------------------------------------------------------
# 2. 原生 classifier —— 定位 Tanh 瓶颈
# ------------------------------------------------------------
section("2. 原生 classifier（Tanh 瓶颈定位）")
print(f"backbone.classifier =\n{backbone.classifier}")
for i, layer in enumerate(backbone.classifier):
    n = sum(p.numel() for p in layer.parameters())
    print(f"  [{i}] {type(layer).__name__:>20}  参数={human(n)}")

# Tanh 饱和区实测
section("2b. Tanh 瓶颈的定量后果（512 维嵌入的饱和比例）")
torch.manual_seed(0)
embed = torch.randn(256, 512) * 1.5          # neck 输出的典型尺度
tanh_out = torch.tanh(embed)
sat = (tanh_out.abs() > 0.95).float().mean().item()
print(f"  |tanh(x)| > 0.95 的比例: {sat * 100:.2f}%  -> 这些维度的梯度被压到接近 0")
print(f"  d(tanh)/dx 在 |x|>2 时 < 0.07，梯度衰减 > 14x")

# ------------------------------------------------------------
# 3. 参数量 / FLOPs 对比
# ------------------------------------------------------------
section("3. MaxViT-T(原) vs MaxViT-V2(改) 的参数量与 FLOPs")

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.modern_cnns import MaxViTClassifier          # noqa: E402
from models.maxvit_v2 import MaxViTv2Classifier          # noqa: E402

num_classes = 1000  # 用统一的类别数做公平对比

cfg_t = {"freeze_strategy": "full", "hidden_dims": [512, 256],
         "dropout_rates": [0.2, 0.1], "activation": "gelu"}
m_t = MaxViTClassifier(num_classes=num_classes, config=cfg_t)
m_t.backbone = m_t.backbone  # noqa
p, pt, gf, ms = measure(m_t, 224)
print(f"MaxViT-T   (原, cls={num_classes}): 总参数={human(p)} 可训练={human(pt)} "
      f"FLOPs={gf:.2f}G CPU={ms:.0f}ms")

variants = {
    "V2-linear": dict(head_type="linear"),
    "V2-cosface": dict(head_type="cosface"),
    "V2-ldam": dict(head_type="ldam", class_counts=[15] * num_classes),
}
for name, extra in variants.items():
    cfg_v2 = {
        "backbone": "maxvit_t", "pretrained": False, "freeze_strategy": "full",
        "pool_type": "gem_max", "use_multiscale": True, "use_channel_gate": True,
        "feat_dim": 512, "neck_dim": 512, "layer_decay": 0.75,
    }
    cfg_v2.update(extra)
    m = MaxViTv2Classifier(num_classes=num_classes, config=cfg_v2)
    p, pt, gf, ms = measure(m, 224)
    print(f"MaxViT-{name:<11}(cls={num_classes}): 总参数={human(p)} 可训练={human(pt)} "
          f"FLOPs={gf:.2f}G CPU={ms:.0f}ms")

# 新增头部模块的参数量
m_v2 = MaxViTv2Classifier(num_classes=num_classes, config={
    "backbone": "maxvit_t", "pretrained": False, "head_type": "cosface"})
for nm in ("channel_gate", "pool", "neck", "head"):
    mod = getattr(m_v2, nm, None)
    if mod is not None:
        print(f"  ├─ {nm:<14} {human(sum(q.numel() for q in mod.parameters()))}")

# ------------------------------------------------------------
# 4. stem 灰度对称化的等价性验证
# ------------------------------------------------------------
section("4. gray_stem 灰度对称化 —— 数学等价性验证")
import copy  # noqa: E402
from models.maxvit_v2 import symmetrize_stem_for_gray  # noqa: E402

torch.manual_seed(1234)
bb1 = tv_models.maxvit_t(weights=None)
bb2 = copy.deepcopy(bb1)                                        # 必须同权重，否则是对照组污染
conv = bb1.stem[0][0]
mean_w = conv.weight.data.mean(dim=1, keepdim=True)             # (64,1,3,3)：通道维平均
gray = torch.rand(2, 1, 224, 224)
rgb = gray.expand(-1, 3, -1, -1).contiguous()
with torch.no_grad():
    ref = torch.nn.functional.conv2d(gray, mean_w, bias=None,
                                     stride=conv.stride, padding=conv.padding)
    before = bb1.stem[0][0](rgb)
    symmetrize_stem_for_gray(bb2.stem)
    after = bb2.stem[0][0](rgb)
print(f"  对称化前 conv(rgb) / 灰度卷积 = {(before / (ref + 1e-8)).mean():.4f} (应≈3.0)")
print(f"  对称化后 与灰度卷积的最大绝对误差 = {(after - ref).abs().max():.3e} (应≈0)")
print(f"  参考量级 |ref|.max() = {ref.abs().max():.3f}")

# ------------------------------------------------------------
# 5. MaxVitLayer 内部解剖（local MBConv + global attention 的顺序）
# ------------------------------------------------------------
section("5. MaxVitLayer 内部解剖（blocks[-1].layers[1]）")
layer = backbone.blocks[-1].layers[1]
print(layer)
print("\n  —— 关键子模块参数量 ——")
for n, m in layer.named_modules():
    if n.count(".") <= 2 and any(True for _ in m.parameters()):
        print(f"    {n or '(root)':<40} {type(m).__name__:<22} "
              f"{human(sum(p.numel() for p in m.parameters()))}")

print("\n✅ 结构分析完成")
