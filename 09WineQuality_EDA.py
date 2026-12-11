import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("winequality-red.csv", sep=';')

print("Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicates:", df.duplicated().sum())
print("\nData Types:\n", df.dtypes)

# Mean, Median and Standard Deviation
print("\nStatistics:\n", df.describe().T[['mean', '50%', 'std']])

# Histograms
df.hist(figsize=(12, 10))
plt.tight_layout()
plt.show()

# Boxplots
sns.boxplot(data=df)
plt.xticks(rotation=90)
plt.show()

# Alcohol vs Quality
sns.scatterplot(data=df, x='alcohol', y='quality')
plt.show()

# Correlation Heatmap
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.show()
