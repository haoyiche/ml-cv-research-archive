# This is a sample Python script.

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')

import numpy as np
from scipy.sparse import *
from nn import construct_W
# See PyCharm help at https://www.jetbrains.com/help/pycharm/
import tensorflow as tf
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import seaborn as sns
import matplotlib.pyplot as plt

# Feature Scaling
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

# Split Data
from sklearn.model_selection import train_test_split

# SMOTE
from imblearn.over_sampling import SMOTE

# Tensorflow
import tensorflow as tf

# Scoring
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import pandas as pd

df = pd.read_excel('35-6.xlsx')
print(df.head)
D = df.drop(['Type','flag'],axis=1)
X = D
# X = ((X-np.min(X))/(np.max(X)-np.min(X)))
# X = (X - np.mean(X)) / np.max(np.abs(X))
X = (X - np.mean(X))/np.std(X)
# X = pd.DataFrame(X)
X = X.fillna(0)
print(X,'sdasd')
y = df['flag']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=20)
feature = 1
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import chi2

from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pylab as plt
from sklearn.model_selection import KFold
# create dataset for lightgbm
from sklearn.feature_selection import VarianceThreshold
import lightgbm as lgb
import numpy as np
# x = []
# pvalue = []
# while feature<37:
#     # X_x = SelectKBest(chi2, k=feature).fit_transform(X, y)
#     # _,pvalues = SelectKBest(chi2,k= feature).score_func(X,y)
#     # X = VarianceThreshold(threshold=0.005).fit_transform(X)
#     selector = VarianceThreshold()
#     selector.fit_transform(X)
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=20)
#     print(X_train.shape, y_train.shape)
#     train_data = lgb.Dataset(X_train, label=y_train)
#     validation_data = lgb.Dataset(X_test, label=y_test)
#     params = {
#         "learning_rate": 0.1,
#         'lambda_l1': 0.1,
#         'lambda_l2': 0.2,
#         "max_depth": 4,
#         "objective": "multiclass",
#         "num_class": 8,
#         # lightgbm.basic.LightGBMError: b‘Number of classes should be specified and greater than 1 for multiclass training‘
#     }
#     clf = lgb.train(params, train_data, valid_sets=[validation_data])
#     from sklearn.metrics import roc_auc_score, accuracy_score
#
#     y_pred = clf.predict(X_test)
#     y_pred = [list(x).index(max(x)) for x in y_pred]
#     print("lightGBM")
#     y_pred = pd.DataFrame(y_pred)
#     ann_cm = confusion_matrix(y_test, y_pred)
#     ann_acc = round(accuracy_score(y_pred, y_test) * 100, 2)
#     print(ann_cm)
#     print(ann_acc, '%')
#     print(classification_report(y_pred, y_test))
#     x.append(ann_acc)
#     feature +=1




# print(x)
# # print(pvalues)
# print(selector.variances_)
# array = np.array(selector.variances_)
# print(np.max(array))
# print(np.argmax(array))



import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
np.set_printoptions(threshold=np.inf)
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.model_selection import GridSearchCV

import scipy as sp
np.set_printoptions(threshold=np.inf)

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score

print("开始读入训练数据...")
from sklearn.neural_network import MLPClassifier

classifier= MLPClassifier( random_state=0)


from sklearn.model_selection import GridSearchCV #对人工神经网络进行检查，网格搜索优化参数。
parameters = [{'solver' : ['adam'],'learning_rate' : ['constant'],'learning_rate_init':[0.00101,0.0101,0.101],'max_iter':[100,300,500,700,900]}]
grid_search = GridSearchCV(estimator = classifier,
                           param_grid = parameters,
                           scoring = 'accuracy',
                           cv = 10,
                           n_jobs = -1)


# import time
# start = time.clock()
# grid_search = grid_search.fit(X_train, y_train)
# end = time.clock()
# print (end-start)



k1 = [0.008, 0.009, 0.01, 0.011, 0.012]
for x1 in k1:
    classifier = MLPClassifier(learning_rate_init=x1, random_state=0, max_iter=200, solver='adam',
                               learning_rate='constant')
    classifier.fit(X_train, y_train, )
    accuracies = cross_val_score(estimator=classifier, X=X_train, y=y_train, cv=10)

    print('%.5f' % accuracies.mean())


xx =[0.008,0.009,0.01,0.011,0.012]
yx=[0.71736,0.71539,0.72595,0.72069,0.71977]
plt.figure(figsize=(8,4),dpi=400)
plt.plot(xx,yx,color='blue',linewidth=2)
plt.xlabel('Value of learning_rate_init for model')
plt.ylabel('Cross-Validated accuracy ')

plt.ylim(0.71,0.73)
plt.show()
plt.savefig('ANN_accuracy_1.png', format='png')


parameters = [{'learning_rate_init' : [0.01],'max_iter' :[100,200,300,400,500],'solver' : ['adam'],'learning_rate' : ['constant']}]
grid_search = GridSearchCV(estimator = classifier,
                           param_grid = parameters,
                           scoring = 'accuracy',
                           cv = 10,
                           n_jobs = -1)


# import time
# start = time.clock()
# grid_search = grid_search.fit(X_train, y_train)
# end = time.clock()
# print (end-start)

k2 = [100,200,300,400,500]
for x2 in k2:
    classifier=  MLPClassifier( learning_rate_init =0.01,random_state=0,max_iter=x2,solver = 'adam',learning_rate = 'constant')
    classifier.fit(X_train, y_train)
    accuracies = cross_val_score(estimator = classifier, X = X_train, y = y_train , cv = 10)
    print('%.5f' % accuracies.mean())

xx =  [100,200,300,400,500]
yx=[0.71499,0.72595,0.72595,0.72595,0.72595]
plt.figure(figsize=(8,4),dpi=400)
plt.plot(xx,yx,color='blue',linewidth=2)
plt.xlabel('Value of max_iter for model')
plt.ylabel('Cross-Validated accuracy ')
# plt.title('SVM')
plt.ylim(0.71,0.73)
plt.show()
plt.savefig('ANN_accuracy_2.png', format='png')

from sklearn.model_selection import cross_val_score
classifier= MLPClassifier(learning_rate='constant', learning_rate_init=0.01, max_iter=200,solver='adam',random_state=0)

print(classifier.fit(X_train, y_train))
print("正在保存训练数据结果至文件中...")
y_train_pred= classifier.predict(X_train)
# y_train_pred = pd.DataFrame({'ANN_train_pred': y_train_pred})
# Df = pd.concat([df, y_train_pred ], axis=1)
# writer = pd.ExcelWriter('xx.xlsx', engine='xlsxwriter')
#
# Df.to_excel(writer, sheet_name='Sheet1', index=False)
# writer.save()
print("处理完毕，已保存至文件！")
input("Please press <enter>")

print('训练集精度为：')

print(accuracy_score(y_train, y_train_pred))
from sklearn.metrics import classification_report
print(classification_report(y_train,y_train_pred,digits=5))


classifier.fit(X_test, y_test)
accuracies = cross_val_score(estimator = classifier, X = X_test, y = y_test,cv=10)

y_test_pred= classifier.predict(X_test)
print("正在保存测试结果至文件中...")
y_test_pred = pd.DataFrame({'ANN_test_pred':y_test_pred })
# wDf = pd.concat([y, y_test_pred ], axis=1)
# writer = pd.ExcelWriter('../data/test6041.xlsx', engine='xlsxwriter')
#
# wDf.to_excel(writer, sheet_name='Sheet1', index=False)
# writer.save()
# print("处理完毕，已保存至文件！")
input("Please press <enter>")
print('测试集精度为：')

print(accuracy_score(y_test, y_test_pred))
from sklearn.metrics import classification_report
print(classification_report(y_test,y_test_pred,digits=5))

