# Lab-9: Wine Quality Dataset - Data Preparation & EDA
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA = r""
df = pd.read_csv(f"{DATA}/winequality-red.csv", sep=";")       # 1) file is ';' separated
print("Shape:", df.shape)
print("\nMissing values:\n", df.isna().sum())                  # 2)
print("Duplicate records:", df.duplicated().sum())
print("\nData types:\n", df.dtypes)                            # 3)
print("\nMean / Median / Std:\n", df.describe().T[["mean", "50%", "std"]])                 # 4)

df[num_cols := df.select_dtypes(include="number").columns].hist(bins=20, figsize=(12, 8))  # 5)
plt.suptitle("Histograms"); plt.tight_layout(); plt.show()
df[num_cols].plot(kind="box", figsize=(12, 6))
plt.title("Boxplots"); plt.xticks(rotation=30); plt.tight_layout(); plt.show()

print("\nMean quality by alcohol:\n", df.groupby("alcohol")["quality"].mean())             # 6)
plt.scatter(df["alcohol"], df["quality"], alpha=0.4)
plt.xlabel("Alcohol"); plt.ylabel("Quality"); plt.title("Alcohol vs Wine Quality"); plt.show()
plt.bar(df.groupby("alcohol")["quality"].mean().index,
        df.groupby("alcohol")["quality"].mean().values)
plt.xlabel("Alcohol"); plt.ylabel("Mean Quality"); plt.title("Alcohol vs Quality (Mean)"); plt.show()

plt.figure(figsize=(10, 8))                                                                # 7) correlation heatmap
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap"); plt.show()
