# Lab-8: Titanic Dataset - Data Preparation & EDA
import pandas as pd
import matplotlib.pyplot as plt

DATA = r""
df = pd.read_csv(f"{DATA}/titanic_dataset.csv")                                  # A

print("Shape:", df.shape)                                                        # B
print("\nMissing values:\n", df.isna().sum())
print("\nData types:\n", df.dtypes)
print("\nDuplicate records:", df.duplicated().sum())
print("Average Age :", df["Age"].mean(), "| Average Fare:", df["Fare"].mean())
print("Male passengers  :", (df["Sex"] == "male").sum())
print("Female passengers:", (df["Sex"] == "female").sum())

df = df[["Pclass", "Sex", "Age", "Fare", "Survived"]].copy()                     # C

df["Age"] = df["Age"].fillna(df["Age"].median())                                 # D) handle missing
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
print("\nAfter handling missing:\n", df.isna().sum())

num = ["Pclass", "Age", "Fare"]
df[num].hist(bins=20, figsize=(10, 4))                                           # E
plt.suptitle("Histograms"); plt.tight_layout(); plt.show()
df[num].plot(kind="box", figsize=(10, 5))
plt.title("Boxplots"); plt.tight_layout(); plt.show()

survived = df["Survived"].value_counts()                                         # F
survived.plot(kind="bar", color=["red", "green"])
plt.xticks([0, 1], ["Did Not Survive", "Survived"], rotation=0)
plt.ylabel("Number of Passengers"); plt.title("Survival Distribution"); plt.show()
print("Survival rate:", df["Survived"].mean())
