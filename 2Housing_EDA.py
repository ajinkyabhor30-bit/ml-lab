# Lab-2: Housing Dataset - Histograms & Boxplots (uses House Price_dataset.csv)
import pandas as pd
import matplotlib.pyplot as plt

DATA = r"D:\Ajinkya\Applications\Downloads\TY MLDL Dataset\TY MLDL Dataset"
df = pd.read_csv(f"{DATA}/House Price_dataset.csv")
df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
num = df.select_dtypes(include="number").columns.tolist()
print("Numeric features:", num)
print(df[num].describe().T)

# 1) Histograms for all numerical features
df[num].hist(bins=20, figsize=(12, 8))
plt.suptitle("Histograms - Housing Dataset")
plt.tight_layout()
plt.show()

# 2) Boxplots for all numerical features (points beyond whiskers = outliers)
df[num].plot(kind="box", figsize=(12, 6))
plt.title("Boxplots - Housing Dataset")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# Outlier count using IQR rule: outside [Q1-1.5*IQR, Q3+1.5*IQR]
for col in num:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = df[(df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)]
    print(f"{col}: {len(outliers)} outliers")
