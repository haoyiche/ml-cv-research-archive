import numpy as np

import pandas as pd
import scipy.io

# 从.mat文件中加载数据
mat_data = scipy.io.loadmat('dataset_CaCO3.mat')
# print(mat_data)

# 使用 hstack 进行水平拼接
combined_data = np.hstack((mat_data['spectrum_data'].T,mat_data['content_Ca'], mat_data['content_Mg'], mat_data['content_Si'],))
add_data = np.hstack((mat_data['spectrum_data_add'].T,mat_data['content_Ca_add'], mat_data['content_Mg_add'], mat_data['content_Si_add'],))

df = pd.DataFrame(combined_data)
df1 = pd.DataFrame(add_data)
# 保存为 Excel 文件
df.to_excel('origin_data.xlsx', index=False, header=False)
df1.to_excel('add_data.xlsx',index=False,header=False)