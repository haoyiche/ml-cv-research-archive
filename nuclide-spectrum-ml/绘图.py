import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os



# Define the structure of the research process with Chinese characters
steps = [
    {"step": "定义研究问题和目标", "substeps": ["问题界定：预测石灰石中的特定元素含量", "研究目标：提高预测精度和效率"]},
    {"step": "数据收集和预处理", "substeps": ["数据收集：获取伽马能谱图和元素含量", "数据清洗", "数据标准化", "处理缺失数据"]},
    {"step": "特征工程", "substeps": ["特征选择", "特征构造"]},
    {"step": "选择和训练模型", "substeps": ["模型选择", "模型训练"]},
    {"step": "模型评估和验证", "substeps": ["性能评估：R2、MSE、MAE等"]},
    {"step": "模型解释", "substeps": ["模型解释性分析：特征重要性或类激活映射"]},
]

# Initialize figure
fig, ax = plt.subplots(figsize=(12, 8))

# Define a function to draw the box with text
def draw_box(ax, text, x, y, boxstyle="round,pad=0.3", facecolor="skyblue", edgecolor="black"):
    bbox_props = dict(boxstyle=boxstyle, facecolor=facecolor, edgecolor=edgecolor)
    t = ax.text(x, y, text, ha="center", va="center", size=12,
                bbox=bbox_props, fontweight='bold')
    return t

# Plot each step and substep
y_pos = 0.9  # Start from the top of the plot
for step in steps:
    # Draw main step box
    draw_box(ax, step["step"], 0.5, y_pos)
    y_pos -= 0.1  # Move down for the next substep
    for substep in step["substeps"]:
        draw_box(ax, substep, 0.5, y_pos, boxstyle="round,pad=0.2", facecolor="lightgrey")
        y_pos -= 0.07  # Move down for the next substep

# Draw arrows between steps
arrowprops = dict(facecolor='black', arrowstyle="->")
for i in range(len(steps) - 1):
    ax.annotate('', xy=(0.5, 0.9 - (i + 1) * 0.17), xytext=(0.5, 0.9 - i * 0.17 - 0.1), arrowprops=arrowprops)

# Set plot limits and hide axes
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

plt.title('研究思路框图', fontsize=16, fontweight='bold')
plt.show()