# -*- coding: utf-8 -*-
"""
Sub-center（B4）两个缺陷的直接测量 —— 不训练骨干，秒级出结果。

为什么要这个脚本
----------------
scripts/ablate_subcenter.py 那种"端到端跑几个 epoch 看 train/val"的做法
在这里是无效的：arcface 训练期会给目标类 logit 施加约 -s·m·sinθ ≈ -10 的
间隔惩罚，模型没学到能跨过自己间隔之前，train acc 恒为 0.00%，
三组对照会全都是 0，什么都比不出来。

所以改成直接测量缺陷本身：

  S1 记忆化  固定特征（有真实类别信号 + 强噪声），只训练分类头。
             对比 K=1 / K=3+max / K=3+logsumexp 的 train-val 泛化缺口。
             max 池化若退化成"一张图一个子中心"的最近邻记忆器，
             缺口会显著大于另外两组。

  S2 间隔绕过 统计"池化选中的子中心 == 吃了间隔的主导子中心"的比例。
             旧实现用乘性 `cos * neg_scale`：余弦为负时乘 <1 反而变大，
             max 会选中没吃间隔的那个，间隔等于白加。
             新实现用加性 `cos - neg_margin`，恒定变小。
"""
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"F:\OBWX")

torch.manual_seed(0)

S = 30.0          # margin_scale
M = 0.35          # margin_m
NEG_SCALE = 0.5   # 旧的乘性系数
NEG_MARGIN = 0.5  # 新的加性惩罚


# ============================================================
# S2：间隔是否被绕过
# ============================================================
def margin_bypass_rate(mu, sigma, k=3, n=20000, mode="old"):
    """
    返回：max 池化选中的子中心 **不是** 主导子中心（即间隔被绕过）的比例。
    """
    cos = torch.randn(n, k) * sigma + mu
    dom = cos.argmax(dim=1)                                  # (n,)

    # 主导子中心吃 arcface 间隔：cos(θ + m)
    phi = torch.acos(cos.clamp(-1 + 1e-7, 1 - 1e-7))
    dom_val = torch.cos(phi.gather(1, dom[:, None]).squeeze(1) + M)

    if mode == "old":      # 乘性缩放
        other = cos * NEG_SCALE
    else:                  # 加性惩罚
        other = cos - NEG_MARGIN

    penalized = torch.where(
        F.one_hot(dom, k).bool(),
        dom_val.unsqueeze(1).expand_as(cos),
        other,
    )
    selected = penalized.argmax(dim=1)
    return (selected != dom).float().mean().item()


def run_s2():
    print("=" * 68)
    print("S2  间隔绕过率（max 选中的不是主导子中心的比例，越低越好）")
    print("=" * 68)
    print(f"{'余弦分布':<22}{'旧: cos*0.5':>16}{'新: cos-0.5':>16}")
    for mu, sigma, label in [
        (-0.05, 0.10, "初始化 cos≈N(-.05,.1)"),
        (0.00, 0.15, "训练早期 cos≈N(0,.15)"),
        (0.10, 0.15, "训练中期 cos≈N(.1,.15)"),
        (0.30, 0.15, "训练后期 cos≈N(.3,.15)"),
        (0.50, 0.15, "收敛后  cos≈N(.5,.15)"),
    ]:
        old = margin_bypass_rate(mu, sigma, mode="old")
        new = margin_bypass_rate(mu, sigma, mode="new")
        flag = "  <-- 间隔大面积失效" if old > 0.10 else ""
        print(f"{label:<22}{old*100:>15.1f}%{new*100:>15.1f}%{flag}")


# ============================================================
# S1：记忆化（固定特征，只训练分类头）
# ============================================================
def make_centers(n_classes, dim):
    """类中心必须全局固定 —— train/val 共用同一组，否则任务不可学。"""
    g = torch.Generator().manual_seed(12345)
    return F.normalize(torch.randn(n_classes, dim, generator=g), dim=1)


def make_features(n_per_class, n_classes, dim, noise, seed, centers):
    """
    类中心 + 各向同性噪声。

    量纲注意：D 维下噪声向量范数 ≈ noise * sqrt(D)，而归一化类中心之间的
    典型距离 ≈ sqrt(2)。要任务可学，必须满足 noise * sqrt(D) << sqrt(2)，
    即 D=64 时 noise 应在 0.1 量级而不是 1.0 量级。
    """
    g = torch.Generator().manual_seed(seed)
    x, y = [], []
    for c in range(n_classes):
        x.append(centers[c] + torch.randn(n_per_class, dim, generator=g) * noise)
        y.append(torch.full((n_per_class,), c, dtype=torch.long))
    return torch.cat(x), torch.cat(y)


def train_head(k, pool, steps=600, lr=1e-2, noise=0.09):
    from models.maxvit_v2 import MarginHead

    C, D, N_TRAIN, N_VAL = 12, 64, 15, 40
    centers = make_centers(C, D)
    xtr, ytr = make_features(N_TRAIN, C, D, noise, seed=1, centers=centers)
    xva, yva = make_features(N_VAL, C, D, noise, seed=2, centers=centers)

    torch.manual_seed(0)
    head = MarginHead(D, C, head_type="arcface", s=S, m=M,
                      num_subcenters=k, neg_margin=NEG_MARGIN,
                      subcenter_pool=pool)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)

    for _ in range(steps):
        head.train()
        opt.zero_grad()
        loss = F.cross_entropy(head(xtr, ytr), ytr)
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        tr = head(xtr).argmax(1).eq(ytr).float().mean().item() * 100
        va = head(xva).argmax(1).eq(yva).float().mean().item() * 100
    return tr, va


def run_s1():
    print()
    print("=" * 70)
    print("S1  记忆化测试（固定特征 + 只训练分类头，12 类 / 每类 15 张）")
    print("=" * 70)
    print("噪声越大任务越难；只有在任务**可学**的档位（val 明显高于 8.3%")
    print("随机基线）上，train-val 缺口才是有意义的泛化指标。")
    for noise in (0.05, 0.09, 0.14):
        print(f"\n--- 噪声 std={noise} ---")
        print(f"{'配置':<30}{'train':>10}{'val':>10}{'gap':>10}")
        for label, k, pool in [
            ("A. K=1 基线", 1, "logsumexp"),
            ("B. K=3 + max（旧行为）", 3, "max"),
            ("C. K=3 + logsumexp（修复后）", 3, "logsumexp"),
        ]:
            tr, va = train_head(k, pool, noise=noise)
            print(f"{label:<30}{tr:>9.1f}%{va:>9.1f}%{tr-va:>+9.1f}")
    print("\ngap = train - val。B 组若在可学档位上缺口明显大于 A/C，")
    print("说明 max 池化确实把子中心变成了记忆器而不是噪声吸收器。")


if __name__ == "__main__":
    run_s2()
    run_s1()
