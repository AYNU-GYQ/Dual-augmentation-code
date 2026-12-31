"""
指数移动平均（EMA）权重

为什么要用
----------
本项目用 CosineWarmRestarts（training/train.py::create_scheduler），学习率每 T_0 轮会
**重新启动回到峰值**，训练末期的权重一直在震荡；而 best checkpoint 的挑选又是
`val_acc > best_val_acc + 0.1` 这种带阈值的贪心策略（train.py:312），非常依赖单轮噪声。

EMA 对参数做指数平滑，等价于"把最后若干次迭代的权重平均起来"，在细粒度 / 小样本任务上
是稳定 +0.3~0.8% 的低成本手段（DINO / MoCo / BYOL 一脉自监督方法的核心组件；
2025 年 DINOv3 微调实践中被明确列为"极其重要"的一环）。

注意
----
* EMA 只统计**可训练参数**与 BN 的 running 统计量；不要把它写进 optimizer。
* DDP 下要拿 `model.module` 的参数去更新。
* 推理前需要把 EMA 权重拷回模型（`apply()`），或直接用 `ema.ema` 前向。
"""

import copy
import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _unwrap(model: nn.Module) -> nn.Module:
    """取出 DDP / DataParallel 包裹下的真实模型。"""
    return model.module if hasattr(model, "module") else model


class ModelEMA:
    """
    权重指数移动平均。

    Args:
        model:        任意 nn.Module（可以是 DDP 包裹后的）
        decay:        基础衰减率，默认 0.9995（80 epoch、batch 256 量级下经验值）
        warmup_steps: 前 N 步让 decay 从 0 线性爬到目标值，避免训练初期
                      被随机初始化的新分类头"污染"；默认 200 步
        device:       EMA 副本所在设备；默认跟随模型
    """

    def __init__(self, model: nn.Module, decay: float = 0.9995,
                 warmup_steps: int = 200, device=None):
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self.num_updates = 0

        src = _unwrap(model)
        self.ema = copy.deepcopy(src)
        if device is not None:
            self.ema = self.ema.to(device=device)
        self.ema.eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        logger.info(f"📈 EMA 已启用: decay={decay}, warmup_steps={warmup_steps}")

    def _current_decay(self) -> float:
        if self.warmup_steps <= 0:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (self.warmup_steps + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """在每个 optimizer.step() 之后调用一次。"""
        self.num_updates += 1
        d = self._current_decay()

        src = _unwrap(model)
        src_sd = src.state_dict()
        ema_sd = self.ema.state_dict()

        for k, v_ema in ema_sd.items():
            v_src = src_sd.get(k, None)
            if v_src is None:
                continue
            if v_src.dtype.is_floating_point:
                v_ema.mul_(d).add_(v_src.detach().to(v_ema.device), alpha=1.0 - d)
            else:
                v_ema.copy_(v_src.detach().to(v_ema.device))

    def state_dict(self):
        return {"ema": self.ema.state_dict(), "num_updates": self.num_updates}

    def load_state_dict(self, sd):
        self.ema.load_state_dict(sd["ema"])
        self.num_updates = sd.get("num_updates", 0)

    @torch.no_grad()
    def apply(self, model: nn.Module) -> None:
        """把 EMA 权重原地拷回 model（拷完即可直接 eval / 保存）。"""
        _unwrap(model).load_state_dict(self.ema.state_dict())

    def eval_forward(self, x):
        """用 EMA 权重做一次前向（不改动原模型）。"""
        was_training = self.ema.training
        self.ema.eval()
        out = self.ema(x)
        self.ema.train(was_training)
        return out
