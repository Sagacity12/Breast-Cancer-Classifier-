import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer()
print(cancer)
cancer.keys()
# dict_keys(['data', 'target', 'target', 'target_names', 'DESCR', 'feature_names'])
# print(cancer['DESCR'])
# print(cancer['target'])
# print(cancer['feature_names'])
# print(cancer['target_names'])
# print(cancer['data'])

df_cancer = pd.DataFrame(
    np.c_[cancer['data'],
    cancer['target']],
    columns= np.append(
        cancer['feature_names'],
        ['target']))
print(df_cancer.head())
print(df_cancer.tail())

sns.pairplot(df_cancer, hue= 'target', vars = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness'])
plt.show()

plt.figure()
sns.countplot(df_cancer['target'])
plt.show()

plt.figure()
sns.scatterplot(x = 'mean area', y = 'mean smoothness', hue = 'target', data= df_cancer)
plt.show()

plt.figure(figsize=(20,20))
sns.heatmap(df_cancer.corr(), annot= True)
plt.show()