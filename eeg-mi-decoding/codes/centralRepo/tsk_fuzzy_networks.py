#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TSK模糊系统与深度学习的融合网络架构
包含1型和2型TSK模糊系统的实现

性能目标：
- 基本要求: >80% (超过FBMSNet基线)
- 优秀标准: >83% (超越现有SOTA方法)
- 卓越标准: >85% (显著创新)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


class Type1TSKLayer(nn.Module):
    """
    1型TSK模糊层实现
    Args:
        input_dim: 输入特征维度
        num_rules: 模糊规则数量
        output_dim: 输出类别数量
    """
    def __init__(self, input_dim, num_rules=5, output_dim=4):
        super(Type1TSKLayer, self).__init__()
        
        self.input_dim = input_dim
        self.num_rules = num_rules
        self.output_dim = output_dim
        
        # 初始化模糊中心点 (可学习的参数)
        self.centers = nn.Parameter(torch.randn(num_rules, input_dim))
        # 初始化模糊宽度
        self.widths = nn.Parameter(torch.ones(num_rules, input_dim))
        
        # TSK模糊规则参数 (线性组合) - 包含偏置项
        self.antecedent_params = nn.Parameter(torch.randn(num_rules, input_dim + 1))
        
        # 后件参数 (每个规则对每个类别的权重向量)
        self.consequent_params = nn.Parameter(torch.randn(num_rules, output_dim))
        
        # 初始化
        nn.init.xavier_uniform_(self.antecedent_params)
        nn.init.xavier_uniform_(self.consequent_params)
        
    def forward(self, x):
        """
        TSK模糊推理前向传播
        Args:
            x: 输入特征 [batch_size, input_dim]
        Returns:
            output: 模糊推理输出 [batch_size, output_dim]
            membership: 隶属度 [batch_size, num_rules]
        """
        batch_size = x.size(0)
        
        # 计算隶属度函数 (高斯型)
        # x: [batch_size, input_dim] -> [batch_size, 1, input_dim]
        x_expanded = x.unsqueeze(1)  # [batch_size, 1, input_dim]
        centers_expanded = self.centers.unsqueeze(0)  # [1, num_rules, input_dim]
        widths_expanded = self.widths.unsqueeze(0)  # [1, num_rules, input_dim]
        
        # 高斯隶属度计算
        membership = torch.exp(-0.5 * torch.sum(
            ((x_expanded - centers_expanded) / widths_expanded) ** 2, dim=2
        ))  # [batch_size, num_rules]
        
        # 计算规则激活强度
        rule_strength = F.softmax(membership, dim=1)  # 归一化激活强度
        
        # TSK后件计算 (每个规则的线性组合)
        # 扩展输入用于线性组合: [batch_size, input_dim] -> [batch_size, input_dim + 1]
        x_extended = torch.cat([x, torch.ones(batch_size, 1, device=x.device)], dim=1)
        
        # 批量线性组合: [batch, input_dim+1] @ [num_rules, input_dim+1]^T -> [batch, num_rules]
        linear_combo = torch.matmul(x_extended, self.antecedent_params.t())
        linear_combo = torch.tanh(linear_combo)  # 非线性激活
        
        # 规则输出: 逐规则的权重向量按标量调制 -> [batch, num_rules, output_dim]
        rule_outputs = linear_combo.unsqueeze(2) * self.consequent_params.unsqueeze(0)
        
        # 加权平均 (去模糊化)
        output = torch.sum(rule_strength.unsqueeze(2) * rule_outputs, dim=1)
        
        return output, membership


class Type2TSKLayer(nn.Module):
    """
    2型TSK模糊层实现 - 处理更复杂的不确定性
    Args:
        input_dim: 输入特征维度
        num_rules: 模糊规则数量
        output_dim: 输出类别数量
    """
    def __init__(self, input_dim, num_rules=5, output_dim=4, fuzziness=0.1):
        super(Type2TSKLayer, self).__init__()
        
        self.input_dim = input_dim
        self.num_rules = num_rules
        self.output_dim = output_dim
        self.fuzziness = fuzziness
        
        # 1型TSK的核心组件
        self.tsk1 = Type1TSKLayer(input_dim, num_rules, output_dim)
        
        # 2型TSK特有的区间值参数
        self.upper_centers = nn.Parameter(torch.randn(num_rules, input_dim))
        self.lower_centers = nn.Parameter(torch.randn(num_rules, input_dim))
        self.upper_widths = nn.Parameter(torch.ones(num_rules, input_dim))
        self.lower_widths = nn.Parameter(torch.ones(num_rules, input_dim))
        
        # 区间权重参数
        self.interval_weights = nn.Parameter(torch.ones(num_rules))
        
    def forward(self, x):
        """
        2型TSK模糊推理前向传播
        """
        batch_size = x.size(0)
        
        # 1型TSK推理
        type1_output, base_membership = self.tsk1(x)
        
        # 计算上下界隶属度
        x_expanded = x.unsqueeze(1)
        
        # 上界计算
        upper_membership = torch.exp(-0.5 * torch.sum(
            ((x_expanded - self.upper_centers.unsqueeze(0)) / self.upper_widths.unsqueeze(0)) ** 2, dim=2
        ))
        
        # 下界计算  
        lower_membership = torch.exp(-0.5 * torch.sum(
            ((x_expanded - self.lower_centers.unsqueeze(0)) / self.lower_widths.unsqueeze(0)) ** 2, dim=2
        ))
        
        # 区间权重调整
        interval_adjustment = torch.sigmoid(self.interval_weights).unsqueeze(0)
        
        # 结合1型和2型推理结果
        type2_membership = (upper_membership + lower_membership) / 2 * interval_adjustment
        
        # 最终输出结合
        final_membership = (base_membership + type2_membership) / 2
        final_rule_strength = F.softmax(final_membership, dim=1)
        
        # 应用规则强度到1型输出
        weight_factor = torch.sum(final_rule_strength, dim=1, keepdim=True)
        
        output = type1_output * (1 + self.fuzziness * (weight_factor - 0.5))
        
        return output, final_membership


class TSKCNN(nn.Module):
    """
    TSK与卷积神经网络结合的架构
    """
    def __init__(self, nChan=22, nTime=1000, nClass=4, num_rules=8, fuzzy_type=1):
        super(TSKCNN, self).__init__()
        
        self.nChan = nChan
        self.nTime = nTime
        self.nClass = nClass
        self.num_rules = num_rules
        self.fuzzy_type = fuzzy_type
        
        # CNN特征提取器
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(9, 64, kernel_size=(1, 25), padding=(0, 12)),
            nn.BatchNorm2d(64),
            nn.ELU(),
            nn.MaxPool2d((1, 2))
        )
        
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(nChan, 1), groups=64),
            nn.BatchNorm2d(128),
            nn.ELU(),
            nn.MaxPool2d((1, 2))
        )
        
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=(1, 15), padding=(0, 7)),
            nn.BatchNorm2d(256),
            nn.ELU(),
            nn.MaxPool2d((1, 4))
        )
        
        # 计算CNN输出尺寸
        self.feature_dim = self._get_cnn_output_size()
        
        # TSK模糊层
        if fuzzy_type == 1:
            self.tsk_layer = Type1TSKLayer(self.feature_dim, num_rules, nClass)
        else:
            self.tsk_layer = Type2TSKLayer(self.feature_dim, num_rules, nClass)
        
        # 最终分类层
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(nClass, nClass),
            nn.LogSoftmax(dim=1)
        )
        
    def _get_cnn_output_size(self):
        with torch.no_grad():
            with torch.cuda.device(0) if torch.cuda.is_available() else torch.noop():
                dummy_input = torch.zeros(1, 9, self.nChan, self.nTime)
                x = self.conv_block1(dummy_input)
                x = self.conv_block2(x)
                x = self.conv_block3(x)
                return x.numel()
    
    def forward(self, x):
        # CNN特征提取
        features = self.conv_block1(x)
        features = self.conv_block2(features)
        features = self.conv_block3(features)
        
        # 展平为TSK输入
        features_flat = torch.flatten(features, start_dim=1)
        
        # TSK模糊推理
        tsk_output, membership = self.tsk_layer(features_flat)
        
        # 最终分类
        final_output = self.classifier(tsk_output)
        
        return final_output, {
            'features': features_flat,
            'membership': membership,
            'tsk_output': tsk_output
        }


class TSKFBMSNet(nn.Module):
    """
    TSK与FBMSNet (Filter-Bank Multi-Scale CNN)结合
    """
    def __init__(self, nChan=22, nTime=1000, nClass=4, num_rules=12, fuzzy_type=2):
        super(TSKFBMSNet, self).__init__()
        
        self.nChan = nChan
        self.nTime = nTime
        self.nClass = nClass
        self.num_rules = num_rules
        self.fuzzy_type = fuzzy_type
        
        # FBMSNet的多尺度滤波器组
        self.filter_banks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=(1, kernel_size), padding=(0, kernel_size//2)),
                nn.BatchNorm2d(16),
                nn.ELU(),
                nn.MaxPool2d((1, 4))
            ) for kernel_size in [64, 32, 16, 8]
        ])
        
        # 特征融合层
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(nChan, 1), groups=64),
            nn.BatchNorm2d(128),
            nn.ELU(),
            nn.MaxPool2d((1, 2)),
            nn.Dropout(0.5)
        )
        
        # 全局池化与降维，显著降低TSK输入维度，缓解过拟合
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.tsk_input_dim = 128  # 来自feature_fusion的通道数
        self.feature_proj = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(self.tsk_input_dim, self.tsk_input_dim),
            nn.ELU()
        )
        
        # TSK模糊层
        if fuzzy_type == 1:
            self.tsk_layer = Type1TSKLayer(self.tsk_input_dim, num_rules, nClass)
        else:
            self.tsk_layer = Type2TSKLayer(self.tsk_input_dim, num_rules, nClass)
        
        # 最终分类层
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(nClass, nClass),
            nn.LogSoftmax(dim=1)
        )
    
    def _get_fbms_output_size(self):
        # 不再依赖动态计算，固定为全局池化后的通道数
        return self.tsk_input_dim
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # 应用多尺度滤波器组
        filter_outputs = []
        for i, fb in enumerate(self.filter_banks):
            # 假设输入x是 [batch, 9, nChan, nTime]，我们选择特定频带
            fb_input = x[:, i:i+1, :, :] if x.size(1) > 1 else x
            filter_outputs.append(fb(fb_input))
        
        # 特征融合
        combined_features = torch.cat(filter_outputs, dim=1)
        features = self.feature_fusion(combined_features)
        
        # 全局平均池化并降维
        pooled = self.global_pool(features)
        features_flat = self.feature_proj(pooled)
        
        # TSK模糊推理
        tsk_output, membership = self.tsk_layer(features_flat)
        
        # 最终分类
        final_output = self.classifier(tsk_output)
        
        return final_output, {
            'features': features_flat,
            'membership': membership,
            'tsk_output': tsk_output,
            'filter_outputs': filter_outputs
        }


class TSKTransformer(nn.Module):
    """
    TSK与Transformer结合的架构架构，用于处理序列时序特征
    """
    def __init__(self, nChan=22, nTime=1000, nClass=4, num_rules=15, fuzzy_type=2):
        super(TSKTransformer, self).__init__()
        
        self.nChan = nChan
        self.nTime = nTime
        self.nClass = nClass
        self.num_rules = num_rules
        self.fuzzy_type = fuzzy_type
        self.d_model = 128
        
        # 前置特征提取
        self.input_projection = nn.Linear(nChan * 9, self.d_model)
        
        # 位置编码
        self.pos_encoding = self._create_positional_encoding(nTime, self.d_model)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=8,
            dim_feedforward=256,
            dropout=0.1
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)
        
        # TSK模糊层
        if fuzzy_type == 1:
            self.tsk_layer = Type1TSKLayer(self.d_model, num_rules, nClass)
        else:
            self.tsk_layer = Type2TSKLayer(self.d_model, num_rules, nClass)
        
        # 最终分类层
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(nClass, nClass),
            nn.LogSoftmax(dim=1)
        )
    
    def _create_positional_encoding(self, seq_len, d_model):
        pe = torch.zeros(seq_len, d_model)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe  # 保持 [seq_len, d_model] 的形状
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # 将多频带数据重塑为序列格式 [batch, nTime, nChan*9]
        x_reshaped = x.permute(0, 3, 1, 2).contiguous().view(batch_size, self.nTime, self.nChan * 9)
        
        # 输入投影
        x_projected = self.input_projection(x_reshaped) * math.sqrt(self.d_model)
        
        # 添加位置编码
        if self.pos_encoding.device != x_projected.device:
            self.pos_encoding = self.pos_encoding.to(x_projected.device)
        
        x_with_pos = x_projected + self.pos_encoding.unsqueeze(0)
        
        # Transformer编码
        transformer_output = self.transformer_encoder(x_with_pos.transpose(0, 1))
        
        # 全局平均池化 - 取最后一个时间步的输出
        pooled_features = transformer_output[-1, :, :]
        
        # TSK模糊推理
        tsk_output, membership = self.tsk_layer(pooled_features)
        
        # 最终分类
        final_output = self.classifier(tsk_output)
        
        return final_output, {
            'features': pooled_features,
            'membership': membership,
            'tsk_output': tsk_output,
            'transformer_output': transformer_output
        }


# 导出函数
def get_tsk_network(network_name, nChan=22, nTime=1000, nClass=4, **kwargs):
    """
    根据名称获取TSK网络
    """
    if network_name == 'TSK_CNN':
        return TSKCNN(nChan=nChan, nTime=nTime, nClass=nClass, **kwargs)
    elif network_name == 'TSK_FBMSNet':
        return TSKFBMSNet(nChan=nChan, nTime=nTime, nClass=nClass, **kwargs)
    elif network_name == 'TSK_Transformer':
        return TSKTransformer(nChan=nChan, nTime=nTime, nClass=nClass, **kwargs)
    else:
        raise ValueError(f"Unknown TSK network: {network_name}")


if __name__ == "__main__":
    # 测试所有TSK网络
    print("=== TSK网络测试 ===")
    
    # 测试参数
    nChan, nTime, nClass = 22, 1000, 4
    batch_size = 2
    
    # 创建测试输入
    test_input = torch.randn(batch_size, 9, nChan, nTime)
    print(f"测试输入形状: {test_input.shape}")
    
    # 测试TSK_CNN
    print("\n--- TSK_CNN测试 ---")
    tsk_cnn = TSKCNN(nChan=nChan, nTime=nTime, nClass=nClass, num_rules=8, fuzzy_type=1)
    net_output, net_info = tsk_cnn(test_input)
    print(f"输出形状: {net_output.shape}")
    print(f"参数数量: {sum(p.numel() for p in tsk_cnn.parameters()):,}")
    
    # 测试TSK_FBMSNet
    print("\n--- TSK_FBMSNet测试 ---")
    tsk_fbms = TSKFBMSNet(nChan=nChan, nTime=nTime, nClass=nClass, num_rules=12, fuzzy_type=2)
    net_output, net_info = tsk_fbms(test_input)
    print(f"输出形状: {net_output.shape}")
    print(f"参数数量: {sum(p.numel() for p in tsk_fbms.parameters()):,}")
    
    # 测试TSK_Transformer
    print("\n--- TSK_Transformer测试 ---")
    tsk_transformer = TSKTransformer(nChan=nChan, nTime=nTime, nClass=nClass, num_rules=15, fuzzy_type=2)
    net_output, net_info = tsk_transformer(test_input)
    print(f"输出形状: {net_output.shape}")
    print(f"参数数量: {sum(p.numel() for p in tsk_transformer.parameters()):,}")
    
    print("\n=== 所有TSK网络测试完成 ===")
