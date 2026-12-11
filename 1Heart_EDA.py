import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("heart.csv")
df.columns = df.columns.str.strip().str.lower()
df.rename(columns={'chestpain':'cp', 'restbp':'trestbps'}, inplace=True)

print("Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())
print("\nData Types:\n", df.dtypes)
print("\nZero Values:\n", (df == 0).sum())
print("\nMean Age:", df['age'].mean())

data = df[['age', 'sex', 'cp', 'trestbps', 'chol']]
print("\nSelected Columns:\n", data.head())

train, test = train_test_split(data, test_size=0.25, random_state=42)
print("Training:", train.shape)
print("Testing:", test.shape)
