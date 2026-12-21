#!/usr/bin/env python
# coding: utf-8

"""
TSK 模糊网络（优化版）
- 提供 TSKCNN / TSKFBMSNet / TSKEEGNet 三种模型
- 支持 Type-1 / Type-2 TSK 层，成员子空间投影（membership_dim）与 LayerNorm
- 支持 SE 通道注意力、可选 TemporalMix、多分支时域卷积
- 支持残差线性头 + TSK 头的可学习融合（scalar/gate）
- 集成 DANN（GRL + 域判别器）输出 domain_logits

输入形状约定：x 为 [batch, 9, nChan, nTime]
前向返回：(log_probs, features)，其中 features 用于 DANN/MMD 等对齐损失
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# 复用已有的约束卷积/全连接（与工程内其他网络保持一致）
try:
    from .networks import Conv2dWithConstraint, LinearWithConstraint
except Exception:
    # 兼容相对导入失败的场景
    from networks import Conv2dWithConstraint, LinearWithConstraint


# ============ 通用模块 ============

def get_norm(norm_type: str, num_features: int) -> nn.Module:
    norm_type = (norm_type or 'gn').lower()
    if norm_type == 'in':
        return nn.InstanceNorm2d(num_features, affine=True, track_running_stats=False)
    if norm_type == 'bn':
        return nn.BatchNorm2d(num_features)
    # 默认 GroupNorm：每组通道数尽量均衡
    num_groups = max(1, min(8, num_features))
    while num_features % num_groups != 0 and num_groups > 1:
        num_groups -= 1
    return nn.GroupNorm(num_groups=num_groups, num_channels=num_features)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(self.avg(x))
        return x * w


class TemporalMix(nn.Module):
    """多分支时域卷积，增强时序鲁棒性。
    输入: [B, C, H(=1或通道维度), T]，在时间维做不同感受野的分支，再拼接映射回 C。
    """
    def __init__(self, in_channels: int, branches=(3, 7, 15, 31), norm_type: str = 'gn'):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=(1, k), padding=(0, k // 2), groups=in_channels, bias=False),
                get_norm(norm_type, in_channels),
                nn.ELU(inplace=True),
            )
            for k in branches
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channels * len(branches), in_channels, kernel_size=1, bias=False),
            get_norm(norm_type, in_channels),
            nn.ELU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [b(x) for b in self.branches]
        x = torch.cat(outs, dim=1)
        return self.fuse(x)


class GradReverseFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


class GradReverse(nn.Module):
    def __init__(self, lambd: float = 1.0):
        super().__init__()
        self.lambd = lambd

    def forward(self, x: torch.Tensor, lambd: Optional[float] = None) -> torch.Tensor:
        return GradReverseFunction.apply(x, self.lambd if lambd is None else float(lambd))


# ============ Cosine 分类头（可选，无 margin） =========
class CosineHead(nn.Module):
    def __init__(self, feat_dim: int, num_classes: int, scale: float = 16.0):
        super().__init__()
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.randn(num_classes, feat_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: [B, D]
        f = F.normalize(features, dim=1)
        w = F.normalize(self.weight, dim=1)
        logits = self.scale * torch.matmul(f, w.t())
        return logits

# ============ TSK 层（含子空间投影 + LayerNorm） ============

class Type1TSKLayer(nn.Module):
    def __init__(self, input_dim: int, num_rules: int = 4, num_classes: int = 4,
                 membership_dim: Optional[int] = None, membership_tau: float = 1.0):
        super().__init__()
        self.input_dim = input_dim
        self.num_rules = num_rules
        self.num_classes = num_classes
        self.mem_dim = membership_dim or input_dim

        # 子空间投影 + 归一化
        self.mem_proj = nn.Linear(input_dim, self.mem_dim, bias=True)
        self.mem_norm = nn.LayerNorm(self.mem_dim)

        # 高斯隶属度：中心 + 标准差（共享）
        self.rule_centers = nn.Parameter(torch.randn(num_rules, self.mem_dim) * 0.1)
        # 使用 log_tau 并放宽 clamp 到 (0.2, 10.0)
        init_tau = max(0.2, min(10.0, float(membership_tau)))
        self.log_tau = nn.Parameter(torch.tensor(math.log(init_tau), dtype=torch.float))

        # 每条规则对类别的线性后件（不依赖输入，稳定）
        self.consequents = nn.Parameter(torch.zeros(num_rules, num_classes))
        nn.init.xavier_uniform_(self.consequents)

    def forward(self, x: torch.Tensor):
        # x: [B, D_in]
        z = self.mem_norm(self.mem_proj(x))  # [B, mem_dim]

        # 计算隶属度（各规则的高斯激活）
        tau = torch.clamp(self.log_tau, math.log(0.2), math.log(10.0)).exp()
        # [B, R, M]
        diff = z.unsqueeze(1) - self.rule_centers.unsqueeze(0)
        dist2 = (diff.pow(2)).sum(dim=2)  # [B, R]
        membership = torch.exp(-0.5 * dist2 / (tau * tau + 1e-6))  # [B, R]
        rule_strength = F.softmax(membership, dim=1)

        # 聚合后件得到 logits
        tsk_logits = torch.matmul(rule_strength, self.consequents)  # [B, C]
        return tsk_logits, rule_strength


class Type2TSKLayer(nn.Module):
    def __init__(self, input_dim: int, num_rules: int = 4, num_classes: int = 4,
                 membership_dim: Optional[int] = None, membership_tau: float = 1.0):
        super().__init__()
        self.input_dim = input_dim
        self.num_rules = num_rules
        self.num_classes = num_classes
        self.mem_dim = membership_dim or input_dim

        self.mem_proj = nn.Linear(input_dim, self.mem_dim, bias=True)
        self.mem_norm = nn.LayerNorm(self.mem_dim)

        # 上/下界中心
        self.rule_centers_upper = nn.Parameter(torch.randn(num_rules, self.mem_dim) * 0.1)
        self.rule_centers_lower = nn.Parameter(torch.randn(num_rules, self.mem_dim) * 0.1)
        init_tau = max(0.2, min(10.0, float(membership_tau)))
        self.log_tau_upper = nn.Parameter(torch.tensor(math.log(init_tau), dtype=torch.float))
        self.log_tau_lower = nn.Parameter(torch.tensor(math.log(init_tau), dtype=torch.float))

        self.consequents = nn.Parameter(torch.zeros(num_rules, num_classes))
        nn.init.xavier_uniform_(self.consequents)

    def forward(self, x: torch.Tensor):
        z = self.mem_norm(self.mem_proj(x))

        tau_u = torch.clamp(self.log_tau_upper, math.log(0.2), math.log(10.0)).exp()
        tau_l = torch.clamp(self.log_tau_lower, math.log(0.2), math.log(10.0)).exp()

        diff_u = z.unsqueeze(1) - self.rule_centers_upper.unsqueeze(0)
        dist2_u = (diff_u.pow(2)).sum(dim=2)
        mu_u = torch.exp(-0.5 * dist2_u / (tau_u * tau_u + 1e-6))

        diff_l = z.unsqueeze(1) - self.rule_centers_lower.unsqueeze(0)
        dist2_l = (diff_l.pow(2)).sum(dim=2)
        mu_l = torch.exp(-0.5 * dist2_l / (tau_l * tau_l + 1e-6))

        membership = 0.5 * (mu_u + mu_l)
        rule_strength = F.softmax(membership, dim=1)

        tsk_logits = torch.matmul(rule_strength, self.consequents)
        return tsk_logits, rule_strength


# ============ Backbone 1: TSKCNN ============

class TSKCNN(nn.Module):
    def __init__(self, nChan: int = 22, nTime: int = 1000, nClass: int = 4,
                 num_rules: int = 8, fuzzy_type: int = 1,
                 norm_type: str = 'gn', dropoutP: float = 0.5,
                 membership_dim: Optional[int] = None, membership_tau: float = 1.0):
        super().__init__()
        self.nChan, self.nTime, self.nClass = nChan, nTime, nClass

        self.conv1 = nn.Sequential(
            nn.Conv2d(9, 64, kernel_size=(1, 25), padding=(0, 12), bias=False),
            get_norm(norm_type, 64),
            nn.ELU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            Conv2dWithConstraint(64, 128, kernel_size=(nChan, 1), groups=64, max_norm=2, bias=False),
            get_norm(norm_type, 128),
            nn.ELU(inplace=True),
            nn.AvgPool2d((1, 2)),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=(1, 15), padding=(0, 7), bias=False),
            get_norm(norm_type, 256),
            nn.ELU(inplace=True),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropoutP),
        )

        self.se = SEBlock(256)
        self.adapt_pool = nn.AdaptiveAvgPool2d((1, 1))
        feat_dim = 256

        if fuzzy_type == 1:
            self.tsk = Type1TSKLayer(feat_dim, num_rules, nClass, membership_dim, membership_tau)
        else:
            self.tsk = Type2TSKLayer(feat_dim, num_rules, nClass, membership_dim, membership_tau)

        self.lin_head = nn.Linear(feat_dim, nClass)
        self.mix_logit_alpha = nn.Parameter(torch.tensor(0.0))  # scalar mix（sigmoid 后在 0~1）
        self.mix_gate = nn.Sequential(nn.Linear(feat_dim, 1), nn.Sigmoid())
        self.mix_mode = 'scalar'

    def domain_logits(self, features: torch.Tensor, grl_lambda: float = 1.0) -> torch.Tensor:
        if not hasattr(self, 'grl'):
            self.grl = GradReverse()
            self.domain_disc = nn.Sequential(
                nn.Linear(features.size(1), 128), nn.ReLU(inplace=True),
                nn.Linear(128, 2)
            )
        f = self.grl(features, grl_lambda)
        return self.domain_disc(f)

    def forward(self, x: torch.Tensor):
        # x: [B, 9, nChan, nTime]
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.se(x)
        x = self.adapt_pool(x)
        f = torch.flatten(x, start_dim=1)  # features

        tsk_logits, _ = self.tsk(f)
        lin_logits = self.lin_head(f)

        if self.mix_mode == 'scalar':
            a = torch.sigmoid(self.mix_logit_alpha)
            logits = a * tsk_logits + (1.0 - a) * lin_logits
        else:
            g = self.mix_gate(f)
            logits = g * tsk_logits + (1.0 - g) * lin_logits

        return F.log_softmax(logits, dim=1), f


# ============ Backbone 2: TSKFBMSNet ============

class TSKFBMSNet(nn.Module):
    def __init__(self, nChan: int = 22, nTime: int = 1000, nClass: int = 4,
                 num_rules: int = 8, fuzzy_type: int = 2,
                 norm_type: str = 'gn', dropoutP: float = 0.5,
                 membership_dim: Optional[int] = None, membership_tau: float = 1.0):
        super().__init__()
        self.nChan, self.nTime, self.nClass = nChan, nTime, nClass

        # 简化的 FB 多尺度卷积分支（沿时间）
        banks = [8, 16, 32, 64]
        self.filter_banks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=(1, k), padding=(0, k // 2), bias=False),
                get_norm(norm_type, 16), nn.ELU(inplace=True), nn.AvgPool2d((1, 2))
            )
            for k in banks
        ])
        self.fuse = nn.Sequential(
            Conv2dWithConstraint(16 * len(banks), 128, kernel_size=(nChan, 1), groups=16 * len(banks), max_norm=2, bias=False),
            get_norm(norm_type, 128), nn.ELU(inplace=True), nn.AvgPool2d((1, 2)), nn.Dropout(dropoutP)
        )
        self.se = SEBlock(128)
        self.adapt_pool = nn.AdaptiveAvgPool2d((1, 1))
        feat_dim = 128

        if fuzzy_type == 1:
            self.tsk = Type1TSKLayer(feat_dim, num_rules, nClass, membership_dim, membership_tau)
        else:
            self.tsk = Type2TSKLayer(feat_dim, num_rules, nClass, membership_dim, membership_tau)

        self.lin_head = nn.Linear(feat_dim, nClass)
        self.mix_logit_alpha = nn.Parameter(torch.tensor(0.0))
        self.mix_gate = nn.Sequential(nn.Linear(feat_dim, 1), nn.Sigmoid())
        self.mix_mode = 'scalar'

        self.grl = GradReverse()
        self.domain_disc = nn.Sequential(nn.Linear(feat_dim, 128), nn.ReLU(inplace=True), nn.Linear(128, 2))

    def domain_logits(self, features: torch.Tensor, grl_lambda: float = 1.0) -> torch.Tensor:
        f = self.grl(features, grl_lambda)
        return self.domain_disc(f)

    def forward(self, x: torch.Tensor):
        # x: [B, 9, nChan, nTime]; 选取 4 个频带子集进入不同分支（或循环映射）
        outs = []
        num_banks = len(self.filter_banks)
        for i, fb in enumerate(self.filter_banks):
            b = x[:, i % max(1, min(num_banks, x.size(1))): i % max(1, min(num_banks, x.size(1))) + 1, :, :]
            outs.append(fb(b))
        x = torch.cat(outs, dim=1)
        x = self.fuse(x)
        x = self.se(x)
        x = self.adapt_pool(x)
        f = torch.flatten(x, start_dim=1)

        tsk_logits, _ = self.tsk(f)
        lin_logits = self.lin_head(f)

        a = torch.sigmoid(self.mix_logit_alpha) if self.mix_mode == 'scalar' else self.mix_gate(f)
        logits = a * tsk_logits + (1.0 - a) * lin_logits
        return F.log_softmax(logits, dim=1), f


# ============ Backbone 3: TSKEEGNet（主力） ============

class TSKEEGNet(nn.Module):
    def __init__(self, nChan: int = 22, nTime: int = 1000, nClass: int = 4,
                 F1: int = 16, D: int = 2, F2: int = 32,
                 dropoutP: float = 0.4, kernLength: int = 64,
                 norm_type: str = 'gn',
                 num_rules: int = 4, fuzzy_type: int = 2,
                 membership_dim: Optional[int] = 64, membership_tau: float = 0.8,
                 use_temporal_mix: bool = False, mix_mode: str = 'scalar',
                 head_type: str = 'linear', cos_s: float = 16.0):
        super().__init__()

        self.nChan, self.nTime, self.nClass = nChan, nTime, nClass
        self.mix_mode = mix_mode if mix_mode in ('scalar', 'gate') else 'scalar'
        self.head_type = (head_type or 'linear').lower()
        self.cos_s = float(cos_s)

        # Block-1: 时间卷积（以9个频带为输入通道）
        self.block1 = nn.Sequential(
            nn.Conv2d(9, F1, kernel_size=(1, kernLength), padding=(0, kernLength // 2), bias=False),
            get_norm(norm_type, F1),
        )
        # Block-2: 深度可分 + 空间滤波
        self.block2 = nn.Sequential(
            Conv2dWithConstraint(F1, F1 * D, kernel_size=(nChan, 1), groups=F1, max_norm=1.0, bias=False),
            get_norm(norm_type, F1 * D),
            nn.ELU(inplace=True),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropoutP),
        )
        # Block-3: 可分离卷积
        self.block3 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=1, bias=False),
            get_norm(norm_type, F2),
            nn.ELU(inplace=True),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropoutP),
        )

        self.temporal_mix = TemporalMix(F2, norm_type=norm_type) if use_temporal_mix else None
        self.se = SEBlock(F2)
        self.adapt_pool = nn.AdaptiveAvgPool2d((1, 1))

        feat_dim = F2

        # TSK 层
        if fuzzy_type == 1:
            self.tsk = Type1TSKLayer(feat_dim, num_rules, nClass, membership_dim, membership_tau)
        else:
            self.tsk = Type2TSKLayer(feat_dim, num_rules, nClass, membership_dim, membership_tau)

        # 分类头（线性 or 余弦） + 混合
        if self.head_type == 'cos':
            self.lin_head = CosineHead(feat_dim, nClass, scale=self.cos_s)
        else:
            self.lin_head = nn.Linear(feat_dim, nClass)
        self.mix_logit_alpha = nn.Parameter(torch.tensor(0.0))
        self.mix_gate = nn.Sequential(nn.Linear(feat_dim, 1), nn.Sigmoid())

        # DANN 组件
        self.grl = GradReverse()
        self.domain_disc = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 2)
        )

    def domain_logits(self, features: torch.Tensor, grl_lambda: float = 1.0) -> torch.Tensor:
        f = self.grl(features, grl_lambda)
        return self.domain_disc(f)

    def forward(self, x: torch.Tensor):
        # 输入 [B, 9, nChan, nTime]，以9个频带作为通道直接卷积
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        if self.temporal_mix is not None:
            x = self.temporal_mix(x)
        x = self.se(x)
        x = self.adapt_pool(x)
        f = torch.flatten(x, start_dim=1)  # features for heads & DA

        tsk_logits, _ = self.tsk(f)
        lin_logits = self.lin_head(f)

        if self.mix_mode == 'scalar':
            a = torch.sigmoid(self.mix_logit_alpha)
            logits = a * tsk_logits + (1.0 - a) * lin_logits
        else:
            g = self.mix_gate(f)  # [B, 1]
            logits = g * tsk_logits + (1.0 - g) * lin_logits

        return F.log_softmax(logits, dim=1), f


__all__ = [
    'TSKCNN', 'TSKFBMSNet', 'TSKEEGNet',
    'Type1TSKLayer', 'Type2TSKLayer',
]


