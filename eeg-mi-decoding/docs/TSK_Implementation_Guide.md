# TSK模糊系统实现指南

## 📋 项目概述

根据导师要求，我们成功实现了基于**TSK模糊系统**（Takagi-Sugeno-Kang）的运动想象信号分类模型，完全兼容您现有的项目框架。

### ✅ 已完成的工作

1. **优化的TSK网络架构**（3个）
   - `TSKCNN`: TSK + 卷积神经网络
   - `TSKFBMSNet`: TSK + 滤波器组多尺度网络  
   - `TSKEEGNet`: TSK + EEGNet轻量级架构

2. **完整的训练脚本**
   - `tsk_ho_optimized.py`: Hold-out验证
   - `tsk_cv_optimized.py`: 10折交叉验证

3. **兼容性**
   - ✓ 完全兼容现有`baseModel`训练框架
   - ✓ 使用多视图数据（9频段）
   - ✓ 支持Type-1和Type-2 TSK

---

## 🎯 性能目标

需要超越以下基准（来自参考论文）：

| 数据集 | 验证方式 | 基准（FBMSNet） | TSK目标 |
|--------|----------|-----------------|---------|
| BCI-IV-2a | Hold-out | 79.17% ± 11.13% | **> 80%** |
| BCI-IV-2a | 10-fold CV | 83.83% ± 8.47% | **> 84%** |
| OpenBMI | Hold-out | 70.05% ± 14.51% | **> 71%** |
| OpenBMI | 10-fold CV | 75.93% ± 13.90% | **> 76%** |

---

## 🚀 使用方法

### 1. 测试TSK网络是否正常工作

```bash
cd codes/classify
python test_tsk_networks.py
```

**预期输出**：
- 3个TSK网络全部可用
- 前向传播测试通过
- Type-1和Type-2 TSK都正常工作

### 2. Hold-out验证（推荐先运行）

```bash
# BCI-IV-2a数据集，使用TSKCNN
python codes/classify/tsk_ho_optimized.py 0 TSKCNN 0

# 可选：使用其他网络
python codes/classify/tsk_ho_optimized.py 0 TSKFBMSNet 0
python codes/classify/tsk_ho_optimized.py 0 TSKEEGNet 0

# OpenBMI数据集
python codes/classify/tsk_ho_optimized.py 1 TSKCNN 0
```

**参数说明**：
- 参数1: `0`=BCI-IV-2a, `1`=OpenBMI
- 参数2: 网络名称（`TSKCNN`/`TSKFBMSNet`/`TSKEEGNet`）
- 参数3: GPU编号（`0`或其他）

### 3. 10折交叉验证

```bash
# BCI-IV-2a数据集
python codes/classify/tsk_cv_optimized.py 0 TSKCNN 0

# 其他网络
python codes/classify/tsk_cv_optimized.py 0 TSKFBMSNet 0
python codes/classify/tsk_cv_optimized.py 0 TSKEEGNet 0
```

### 4. 指定被试测试

```bash
# 只测试前3个被试 (Subject 0, 1, 2)
python codes/classify/tsk_ho_optimized.py 0 TSKCNN 0 0,1,2

# 测试特定被试
python codes/classify/tsk_cv_optimized.py 0 TSKFBMSNet 0 5,6,7
```

---

## 📊 网络架构详情

### 1. TSKCNN
- **参数量**: ~271K
- **特点**: 平衡的性能和计算效率
- **TSK规则数**: 4（可调整）
- **适用场景**: 通用性能测试

### 2. TSKFBMSNet  
- **参数量**: ~594K
- **特点**: 多尺度特征提取，更强的表达能力
- **TSK规则数**: 6（可调整）
- **适用场景**: 追求最高性能

### 3. TSKEEGNet
- **参数量**: ~21K
- **特点**: 轻量级，训练速度快
- **TSK规则数**: 4（可调整）
- **适用场景**: 快速迭代和测试

---

## 🔧 技术细节

### TSK模糊系统实现

#### Type-1 TSK
```python
# 使用高斯隶属函数
membership = exp(-0.5 * ||x - center||² / width²)

# 归一化激活强度
rule_strength = softmax(membership)

# TSK后件（线性组合）
output = Σ(rule_strength[i] * consequent[i](x))
```

#### Type-2 TSK
```python
# 在Type-1基础上添加区间值隶属度
upper_membership = ...
lower_membership = ...

# 结合上下界处理不确定性
interval_adjustment = sigmoid(weights)
type2_strength = (upper + lower) / 2 * interval_adjustment
```

### 优化策略

1. **减少规则数量**: 4-6个规则（避免过拟合）
2. **Dropout正则化**: 0.3-0.5（防止过拟合）
3. **改进初始化**: Xavier初始化
4. **学习率**: 1e-3（与原框架保持一致）
5. **早停机制**: 200轮无改善则停止

---

## 📁 文件结构

```
codes/
├── centralRepo/
│   ├── networks.py                          # 已更新，包含TSK导入
│   ├── tsk_fuzzy_networks_optimized.py      # 优化的TSK网络定义
│   ├── baseModel.py                         # 训练框架（无需修改）
│   └── ...
├── classify/
│   ├── tsk_ho_optimized.py                  # Hold-out验证脚本
│   ├── tsk_cv_optimized.py                  # 交叉验证脚本
│   ├── test_tsk_networks.py                 # 快速测试脚本
│   ├── ho.py                                # 原始Ho脚本（参考）
│   └── cv.py                                # 原始CV脚本（参考）
```

---

## 📈 结果分析

### 输出文件位置

**Hold-out验证**:
```
output/bci42a/tsk_ses2Test/[timestamp]/
├── config.csv              # 配置参数
├── results.xls             # Excel格式结果
└── sub0/, sub1/, ...       # 各被试详细结果
```

**交叉验证**:
```
output/bci42a/tsk_cv/[timestamp]/
├── config.csv
├── results.xls
└── sub0/, sub1/, ...
    └── fold0/, fold1/, ...  # 各折结果
```

### 关键指标

- **准确率 (Accuracy)**: 主要评估指标
- **混淆矩阵 (Confusion Matrix)**: 各类别分类详情
- **训练/验证/测试准确率**: 评估过拟合情况

---

## 🎓 与参考论文对比

### 需要对比的三篇论文

1. **FBMSNet** (TBE 2023)
   - 当前最佳基准
   - BCI-IV-2a CV: 83.83%

2. **MSVTNet** (IEEE JBHI 2024)
   - 基于Vision Transformer
   - 多尺度特征提取

3. **MFRC-Net** (IEEE JBHI 2025)
   - 多尺度特征残差网络
   - 最新SOTA方法

### TSK的优势

1. **可解释性**: 模糊规则易于理解
2. **不确定性处理**: Type-2 TSK处理数据不确定性
3. **适应性**: 规则可学习调整
4. **融合能力**: 可与任意深度网络结合

---

## ⚠️ 注意事项

### 1. 数据格式
- TSK网络使用**multiview数据**（9个频段）
- 数据路径: `data/bci42a/multiviewPython/`
- 确保数据已下载并预处理

### 2. GPU使用
- 推荐使用GPU训练（CUDA）
- 如果没有GPU，将参数设为`cpu`
```bash
python tsk_ho_optimized.py 0 TSKCNN cpu
```

### 3. 训练时间估计
- Hold-out (单被试): ~10-30分钟
- 10-fold CV (单被试): ~1-3小时
- 全部9个被试: ~数小时（可并行）

### 4. 常见问题

**Q: 导入错误 "No module named 'tsk_fuzzy_networks_optimized'"**  
A: 确保在正确的目录运行，或检查Python路径

**Q: 数据加载失败**  
A: 检查`data/bci42a/multiviewPython/`目录是否存在

**Q: 性能不如预期**  
A: 尝试调整超参数：
   - `num_rules`: 4-8
   - `fuzzy_type`: 1或2
   - `dropoutP`: 0.3-0.5

---

## 🔄 下一步工作

### 立即可做

1. ✅ **运行快速测试**: 确认所有网络正常
2. 🔄 **运行Hold-out验证**: 快速评估性能
3. 📊 **分析初步结果**: 确定是否需要调整

### 短期目标

1. **优化超参数**: 如果性能不达标
2. **运行完整CV**: 获得可靠的性能评估
3. **对比论文结果**: 准备实验报告

### 长期目标

1. **扩展到OpenBMI**: 验证泛化能力
2. **消融实验**: 分析TSK各组件贡献
3. **论文撰写**: 整理实验结果发表

---

## 📞 技术支持

### 调试技巧

**查看详细错误信息**:
```python
# 在脚本中添加
import traceback
traceback.print_exc()
```

**检查网络输出**:
```python
# 在test_tsk_networks.py中
print(f"Output: {output}")
print(f"Output range: [{output.min()}, {output.max()}]")
```

**可视化TSK规则**:
```python
# 提取TSK层的中心和宽度
for name, param in model.named_parameters():
    if 'tsk' in name:
        print(f"{name}: {param.shape}")
```

---

## 🎉 总结

恭喜！您现在拥有：

✅ **3个优化的TSK网络**  
✅ **完整的训练和评估框架**  
✅ **与您现有代码完全兼容**  
✅ **清晰的性能目标和对比基准**  

**现在就可以开始运行实验了！**

```bash
# 推荐的第一步
python codes/classify/test_tsk_networks.py
python codes/classify/tsk_ho_optimized.py 0 TSKCNN 0
```

祝实验顺利，期待您的TSK模型超越所有基准！🚀

---

**创建日期**: 2025-10-05  
**作者**: AI Assistant  
**版本**: 1.0 - Optimized Implementation









