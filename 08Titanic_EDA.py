import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("titanic_dataset.csv")

print("Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())
print("\nData Types:\n", df.dtypes)
print("\nDuplicates:", df.duplicated().sum())
print("\nAverage Age:", df['Age'].mean())
print("Average Fare:", df['Fare'].mean())
print("\nGender Count:\n", df['Sex'].value_counts())

# Extract columns
data = df[['Pclass', 'Sex', 'Age', 'Fare', 'Survived']].copy()

# Handle missing values
data['Age'] = data['Age'].fillna(data['Age'].median())
data['Fare'] = data['Fare'].fillna(data['Fare'].median())
data['Sex'] = data['Sex'].fillna(data['Sex'].mode()[0])

print("\nCleaned Data:\n", data.head())

# Histograms
data.select_dtypes(include='number').hist(figsize=(10, 8))
plt.tight_layout()
plt.show()

# Boxplots
sns.boxplot(data=data.select_dtypes(include='number'))
plt.show()

# Survival Distribution
sns.countplot(data=data, x='Survived')
plt.show()
