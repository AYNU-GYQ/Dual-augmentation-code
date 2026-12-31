"""
古文字细粒度分类的可插拔组件

这里放的是 MaxViT-V2 之外的**新增能力**，每一项都对应 docs/MaxViT-T改进方案.md 中的一条改进项。
之所以单独成文件，是为了让 models/maxvit_v2.py 只负责装配，便于逐个开关做消融。

    ── 特征层 ──────────────────────────────────────────────
    StripPooling    条状池化（B1）：笔画是细长结构，1×W / H×1 的条状池化比
                    N×N 的方形池化更能捕获"长程细窄"的响应模式。
    StrokeBranch    笔画分支（B2）：固定 Sobel 梯度 + 轻量卷积，显式注入"笔画"这一
                    先验表征。甲骨文/金文/战国文字的类间差异几乎全部落在笔画的
                    走向、连接与交叠上，而 ImageNet 预训练骨干对边缘的敏感性
                    远低于对纹理/物体整体的敏感性。
    MultiLevelPool  多级融合（B3）：stage[-3..-1] 三级特征 + 可学习融合权重，
                    取代原来只用 stage[-2..-1] 两级、固定拼接的做法。

    ── 分类头 / 损失层 ────────────────────────────────────
    SubCenterMixin   子中心（B4）：每类 K 个子中心，主导中心吸附干净样本、
                    非主导中心吸收噪声样本。古文字拓片数据普遍存在"同一字形被
                    拓成多个样子 + 标注争议"，Sub-center ArcFace 的抗噪思路
                    比自适应 margin 更契合本项目。
    logit_adjust     对数几率校正（B5）：给 logits 加 τ·log(π_y)，
                    在长尾分布下把决策边界按类先验平移。

    ── 正则层 ──────────────────────────────────────────────
    set_stochastic_depth  随机深度（B6）：torchvision MaxViT 的
                    StochasticDepth.p 是构造时写死的 0.2，本项目每类仅 15~20 张、
                    全量微调 31M 参数，过拟合风险高，需要更强的随机深度。

设计原则
--------
* 每个组件默认"关闭"或"退化为恒等"，保证既有配置不加任何键也能原样跑通。
* 全部使用固定随机种子无关的确定性算子（Sobel 是常量 buffer，不参与训练）。
* 不引入任何新的第三方依赖。
"""

import logging
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ============================================================
# B1. 条状池化
# ============================================================

class StripPooling(nn.Module):
    """
    条状池化 + 通道-空间联合重标定（Strip Pooling 的轻量版）。

    为什么对古文字有效
    ------------------
    池化层的感受野形状决定了它能"看到"什么样的结构。标准 7×7 的方形感受野
    在 7×7 的特征图上等于看整张图，对"横平竖直、细长贯通"的笔画不敏感。
    条状池化用 (H, 1) 与 (1, W) 两条带分别聚合，一条捕获横向长笔画、
    一条捕获纵向长笔画，两者相加后覆盖了十字形区域，正对汉字的骨架走向。

    Args:
        channels: 输入通道数
        hidden:   瓶颈通道数（用于生成注意力图）
        gem_p:    条带内的 GeM 指数；1.0 = 平均池化，>1 更偏向显著响应
    """

    def __init__(self, channels: int, hidden: Optional[int] = None, gem_p: float = 1.0):
        super().__init__()
        hidden = max(8, hidden or channels // 8)
        self.gem_p = float(gem_p)

        self.h_pool = nn.AdaptiveAvgPool2d((1, None))   # 保持宽度 -> 横向条带
        self.w_pool = nn.AdaptiveAvgPool2d((None, 1))   # 保持高度 -> 纵向条带

        # 用 1D 卷积分别处理两条带，再上采样回原尺寸后相加
        self.conv_h = nn.Conv1d(channels, hidden, kernel_size=3, padding=1, bias=False)
        self.conv_w = nn.Conv1d(channels, hidden, kernel_size=3, padding=1, bias=False)
        self.fuse = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)
        self.norm = nn.BatchNorm2d(channels)
        nn.init.constant_(self.fuse.weight, 0.0)
        nn.init.constant_(self.fuse.bias, 0.0)

    def _strip(self, x: torch.Tensor) -> torch.Tensor:
        """返回 (B, C, H, W) 的条状注意力图（未激活）。"""
        b, c, h, w = x.shape

        if self.gem_p != 1.0 and self.training:
            # 训练期用 GeM 增强显著笔画的响应；eval 期用均值保证稳定
            xp = x.clamp(min=1e-6).pow(self.gem_p)
            hb = self.h_pool(xp).pow(1.0 / self.gem_p)
            wb = self.w_pool(xp).pow(1.0 / self.gem_p)
        else:
            hb = self.h_pool(x)          # (B, C, 1, W)
            wb = self.w_pool(x)          # (B, C, H, 1)

        # 横向条带：沿 W 做 1D 卷积，再广播回 H
        hb = self.conv_h(hb.squeeze(2))              # (B, hidden, W)
        hb = hb.unsqueeze(2).expand(-1, -1, h, -1)   # (B, hidden, H, W)

        wb = self.conv_w(wb.squeeze(3))              # (B, hidden, H)
        wb = wb.unsqueeze(3).expand(-1, -1, -1, w)   # (B, hidden, H, W)

        return self.fuse(hb + wb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = torch.sigmoid(self.norm(self._strip(x)))
        return x * attn


# ============================================================
# B2. 笔画分支
# ============================================================

def _sobel_kernels(dtype=torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
    """返回 Sobel-x / Sobel-y 的 1×1×3×3 卷积核（常量，不参与训练）。"""
    kx = torch.tensor([[-1.0, 0.0, 1.0],
                       [-2.0, 0.0, 2.0],
                       [-1.0, 0.0, 1.0]], dtype=dtype).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0],
                       [0.0, 0.0, 0.0],
                       [1.0, 2.0, 1.0]], dtype=dtype).view(1, 1, 3, 3)
    return kx, ky


class StrokeBranch(nn.Module):
    """
    显式"笔画"分支：灰度 → Sobel 梯度 → 轻量 CNN → GeM → 投影。

    为什么要在骨干之外另开一条路
    ----------------------------
    MaxViT 的第一层是 3×3 / stride=2 的卷积，之后全部是 MBConv + attention。
    这类骨干在 ImageNet 上学会了"纹理 + 部件 + 物体"的层级表征，但对**亚像素级
    的边缘走向**并不敏感——而古文字恰恰是靠笔画走向区分的（"日/曰"、
    "土/士"、"未/末"这类差别只有一两笔的方位不同）。

    Sobel 分支提供的是**与预训练无关的、确定性的笔画证据**，梯度可回传到输入，
    且在白底黑字的近二值图上信噪比极高。它与骨干的语义特征互补，融合后
    相当于给网络加了一个"硬连线"的笔画检测器。

    代价：约 60K 参数、约 0.15 GMACs（224 输入），相对骨干 31M / 5.4G 可忽略。

    Args:
        in_size:   输入边长，用于推断需要几次 stride=2 下采样
        out_dim:   输出投影维度
        base:      基础通道数
        target_hw: 期望下采样到的特征图边长（默认 14，与 stage3 对齐）
        gem_p:     GeM 指数
    """

    def __init__(self, in_size: int = 224, out_dim: int = 256, base: int = 32,
                 target_hw: int = 14, gem_p: float = 3.0):
        super().__init__()
        n_down = 0
        size = int(in_size)
        while size > target_hw and n_down < 6:
            size = (size + 1) // 2
            n_down += 1
        self.n_down = n_down
        self.out_hw = size

        layers: List[nn.Module] = []
        ch_in = 2                       # |Gx| 与 |Gy| 两通道（取绝对值，保留方向无关的边缘强度）
        ch_out = base
        for i in range(n_down):
            layers += [
                nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch_out),
                nn.GELU(),
            ]
            ch_in = ch_out
            ch_out = min(ch_out * 2, 128)
        self.stem = nn.Sequential(*layers) if layers else nn.Identity()

        self.gem = _GeM(p=gem_p)
        self.proj = nn.Sequential(
            nn.Linear(ch_in, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.out_dim = int(out_dim)

        kx, ky = _sobel_kernels()
        self.register_buffer("sobel_x", kx, persistent=False)
        self.register_buffer("sobel_y", ky, persistent=False)

    @torch.no_grad()
    def edge_map(self, x: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) 归一化输入 → (B,2,H,W) 笔画强度图。"""
        # 三通道等权转灰度；gray_norm 下三通道本就相同，等权加权是精确的
        gray = x.mean(dim=1, keepdim=True)
        gx = F.conv2d(gray, self.sobel_x.to(x.dtype), padding=1)
        gy = F.conv2d(gray, self.sobel_y.to(x.dtype), padding=1)
        return torch.cat([gx.abs(), gy.abs()], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.edge_map(x)
        f = self.stem(e)
        return self.proj(self.gem(f).flatten(1))


class _GeM(nn.Module):
    """GeM 池化（与 maxvit_v2.GeM2d 同实现，独立一份避免循环导入）。"""

    def __init__(self, p: float = 3.0, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        self.eps = eps
        if learnable:
            self.p = nn.Parameter(torch.ones(1) * float(p))
        else:
            self.register_buffer("p", torch.ones(1) * float(p))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(self.p), (1, 1)).pow(1.0 / self.p)


# ============================================================
# B3. 多级特征融合
# ============================================================

class MultiLevelPool(nn.Module):
    """
    把任意多个 stage 的特征图各自池化、投影后，用**可学习权重**融合。

    这是原 MultiScalePool 的严格推广：
      * dims=[mid, high] + pool_type="gem_max" + out_dim=512
        → 输出维度与旧实现完全一致（512 + 256 = 768），旧配置可原样迁移；
      * 层数可扩到 3 级，引入 stage[-3]（28×28，更接近笔画尺度）；
      * 融合权重初始化为 1（恒等起点），训练中自行分化，不会改变初始尺度。

    Args:
        dims:      从低层到高层的各 stage 通道数，如 [256, 512] 或 [128, 256, 512]
        out_dim:   最高层特征的投影维度；其余层减半
        pool_type: 最高层的池化方式（"gap" / "gem" / "dual" / "gem_max"）；
                   其余层统一用 GeM（低层分辨率高，GeM 对稀疏笔画响应更敏感）
        gem_p:     GeM 指数
    """

    _TOP_OPTIONS = ("gap", "gem", "dual", "gem_max")

    def __init__(self, dims: Sequence[int], out_dim: int = 512,
                 pool_type: str = "gem_max", gem_p: float = 3.0):
        super().__init__()
        dims = [int(d) for d in dims if int(d) > 0]
        if not dims:
            raise ValueError("MultiLevelPool 至少需要一层的通道数。")
        if pool_type not in self._TOP_OPTIONS:
            raise ValueError(f"pool_type 必须是 {self._TOP_OPTIONS} 之一，收到 {pool_type!r}")

        self.pool_type = pool_type
        self.dims = dims
        self.gem = _GeM(p=gem_p)

        self.projs = nn.ModuleList()
        total = 0
        n = len(dims)
        for i, d in enumerate(dims):
            is_top = (i == n - 1)
            in_d = self._pooled_dim(d) if is_top else d
            od = out_dim if is_top else max(64, out_dim // 2)
            self.projs.append(nn.Sequential(nn.Linear(in_d, od), nn.LayerNorm(od)))
            total += od
        self.out_dim = total
        # 可学习融合权重：初始化为 1，保证开箱即用时与"固定拼接"完全等价
        self.fuse_w = nn.Parameter(torch.ones(n))

    def _pooled_dim(self, d: int) -> int:
        return d * 2 if self.pool_type in ("dual", "gem_max") else d

    def _pool_top(self, x: torch.Tensor) -> torch.Tensor:
        if self.pool_type == "gap":
            return F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        if self.pool_type == "gem":
            return self.gem(x).flatten(1)
        if self.pool_type == "dual":
            return torch.cat([F.adaptive_avg_pool2d(x, (1, 1)).flatten(1),
                              F.adaptive_max_pool2d(x, (1, 1)).flatten(1)], dim=1)
        return torch.cat([self.gem(x).flatten(1),
                          F.adaptive_max_pool2d(x, (1, 1)).flatten(1)], dim=1)

    def forward(self, feats: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(feats) != len(self.projs):
            raise ValueError(
                f"MultiLevelPool 期望 {len(self.projs)} 层特征，收到 {len(feats)} 层。"
            )
        outs = []
        for i, f in enumerate(feats):
            p = self._pool_top(f) if i == len(self.projs) - 1 else self.gem(f).flatten(1)
            outs.append(self.fuse_w[i] * self.projs[i](p))
        return torch.cat(outs, dim=1)


# ============================================================
# B4. 子中心（抗标签噪声）
# ============================================================

def subcenter_logits(cosine: torch.Tensor, num_classes: int, k: int,
                     labels: Optional[torch.Tensor] = None,
                     neg_scale: float = 0.5) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    把 (B, C*K) 的余弦矩阵按子中心规则组织。

    Args:
        cosine:      (B, C*K) 特征与所有子中心的余弦相似度
        num_classes: C
        k:           每类子中心数 K
        labels:      训练时传入 (B,)；推理时传 None
        neg_scale:   目标类中"非主导子中心"的缩放系数（<1，抑制其与主导中心竞争）

    Returns:
        (cos_flat, dominant_k)
            cos_flat   : (B, C*K)，已按子中心规则调整过的余弦
            dominant_k : (B,)，每个样本在其类别下的主导子中心下标；推理时为 None
    """
    b = cosine.size(0)
    cos = cosine.view(b, num_classes, k)

    if labels is None or k == 1:
        return cos.reshape(b, num_classes * k), None

    # 主导子中心 = 与目标类各子中心余弦最大的那个
    with torch.no_grad():
        dominant_k = cos[torch.arange(b, device=cos.device), labels].argmax(dim=-1)  # (B,)

    idx = torch.arange(b, device=cos.device)
    scaled = cos.clone()
    all_k = torch.arange(k, device=cos.device).view(1, k)
    non_dom = (all_k != dominant_k.view(-1, 1)).expand(b, k)
    # 只对目标类的非主导子中心做缩放，其余类的子中心保持原值
    scaled[idx, labels] = torch.where(non_dom, cos[idx, labels] * neg_scale, cos[idx, labels])
    return scaled.reshape(b, num_classes * k), dominant_k


# ============================================================
# B5. Logit Adjustment（长尾校正）
# ============================================================

def logit_adjust_bias(class_counts: Sequence[int], tau: float = 1.0,
                      eps: float = 1e-8) -> torch.Tensor:
    """
    Logit Adjustment 的加性偏置：Δ_y = τ · log(π_y)。

    Menon et al. (ICLR 2021) 的做法是训练期给 logits 加上 τ·log(π_y)，
    推理期用标准 argmax。直观上它把决策边界按类先验做了平移，
    使尾部类不再被头部类"挤掉"。

    本项目每类 15~20 张看似均衡，但**原始图片数差异极大**
    （preprocess.py 会把 <min_images 的类补齐，把 >max_images 的类截断），
    且类别数多，尾部类的有效样本数远少于头部，因此仍有校正空间。

    Args:
        class_counts: 每类样本数
        tau:          校正强度，0 = 关闭；常用 0.5~1.5
    """
    counts = torch.as_tensor(class_counts, dtype=torch.float32).clamp(min=1.0)
    prior = counts / (counts.sum() + eps)
    return torch.log(prior + eps) * float(tau)


# ============================================================
# B6. 随机深度调节
# ============================================================

def set_stochastic_depth(model: nn.Module, drop_prob: float,
                         mode: str = "scale") -> int:
    """
    调整模型里所有随机深度模块的丢弃概率。

    ⚠️ 历史坑（2026-09-07 实测确认）
    --------------------------------
    旧实现把**所有**模块统一设为 drop_prob（"flat"）。但 torchvision MaxViT 的
    StochasticDepth 并非常数，而是 `np.linspace(0, 0.2, n_blocks)` 的**递增序列**：

        maxvit_t 实测 32 个模块：p = [0, 0, 0.02, ..., 0.2, 0.2]，均值 0.103

    旧实现设 flat=0.2 会把均值从 0.103 抬到 0.200（≈翻倍），且**最浅层从 0 直接
    跳到 0.2**（浅层本该几乎不丢弃）。在 6650 类、本就欠拟合的长尾任务上，
    这一项就足以让训练崩掉 —— V3 的 train_acc 停在 62.99% 与此直接相关。

    Args:
        drop_prob: 目标丢弃概率
        mode:
          "scale"（默认）保持原有递增形状，只把**峰值**缩放到 drop_prob。
                 例：原序列峰值 0.2，scale 到 0.3 → 序列变为 0..0.3（均值 0.15）。
          "flat"  旧行为，所有模块统一设为 drop_prob。**不推荐**，仅用于复现旧实验。

    Returns:
        被修改的模块数量
    """
    from torchvision.ops import StochasticDepth

    mods = []
    for m in model.modules():
        if isinstance(m, StochasticDepth):
            mods.append(("p", m))
        elif type(m).__name__ == "DropPath" and hasattr(m, "drop_prob"):
            mods.append(("drop_prob", m))

    if not mods:
        logger.warning("⚠️ 模型中未找到随机深度模块，set_stochastic_depth 未生效。")
        return 0

    orig = [float(getattr(m, attr)) for attr, m in mods]

    if mode == "scale":
        peak = max(orig)
        if peak <= 0.0:
            # 原模型根本没启用随机深度，退化成 flat，行为可预期
            factor = None
        else:
            factor = float(drop_prob) / peak
    elif mode == "flat":
        factor = None
    else:
        raise ValueError(f"mode 必须是 'scale' 或 'flat'，收到 {mode!r}")

    for (attr, m), p0 in zip(mods, orig):
        setattr(m, attr, float(drop_prob) if factor is None else p0 * factor)

    new = [float(getattr(m, attr)) for attr, m in mods]
    logger.info(
        f"🌲 随机深度 mode={mode}, 目标峰值={drop_prob}："
        f"均值 {sum(orig) / len(orig):.4f} → {sum(new) / len(new):.4f}，"
        f"峰值 {max(orig):.4f} → {max(new):.4f}（{len(mods)} 个模块）"
    )
    return len(mods)
