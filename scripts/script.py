import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

california = fetch_california_housing()

print(california.DESCR)

california.target.shape

california.feature_names

pd.set_option('display.precision', 4) 
pd.set_option('display.max_columns', 9) 
pd.set_option('display.width', None)

california_df = pd.DataFrame(california.data, columns=california.feature_names)
california_df['ValorCasa'] = pd.Series(california.target)
california_df.info()

california_df.describe()

muestra =  california_df.sample(frac=0.2, random_state=42)
sns.set(font_scale=2)
sns.set_style("whitegrid")

for feature in california.feature_names:
    plt.figure(figsize=(16,9))
    sns.scatterplot(data=muestra, x=feature, y='ValorCasa', hue='ValorCasa', palette='cool', legend=False)
    plt.show()

    from sklearn.model_selection import train_test_split, LinearRegression

X,y = california.data, california.target
#X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.3, stratify=y, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size= 0.3, random_state = 42)




