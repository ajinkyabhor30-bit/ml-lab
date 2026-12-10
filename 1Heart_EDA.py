# Lab-1: Heart Dataset - Data Preparation & EDA
import pandas as pd
from sklearn.model_selection import train_test_split

DATA = r""  # files here; use "." if same folder
df = pd.read_csv(f"{DATA}/Heart.csv")
df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")

print("Shape:", df.shape)                                             # a)
print("\nMissing values:\n", df.isna().sum())                         # b)
print("\nData types:\n", df.dtypes)                                   # c)
num = df.select_dtypes(include="number").columns
print("\nZero values per numeric column:\n", (df[num] == 0).sum())    # d)
print("\nMean age of patients:", df["Age"].mean())                    # e)

df_sub = df[["Age", "Sex", "ChestPain", "RestBP", "Chol"]].copy()     # f)

train, test = train_test_split(df_sub, test_size=0.25, random_state=42)  # 75% train, 25% test
print("\nTrain shape:", train.shape, "| Test shape:", test.shape)
print(train.head())
