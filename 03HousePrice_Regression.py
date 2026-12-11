import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv("House Price_dataset.csv")
df.columns = df.columns.str.strip().str.lower()

print("Missing Values:\n", df.isnull().sum())

# Relationship between size and price
size = next((c for c in ['size', 'sqft', 'sqft_living', 'house_size'] if c in df.columns), None)
if size:
    sns.scatterplot(data=df, x=size, y='price')
    plt.show()

# Select features and target
X = df.select_dtypes(include='number').drop(columns=['price', 'id'], errors='ignore')
y = df['price']
data = pd.concat([X, y], axis=1).dropna()
X, y = data.drop(columns='price'), data['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, pred))
print("MAE:", mean_absolute_error(y_test, pred))
print("R2:", r2_score(y_test, pred))

plt.scatter(y_test, pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.show()
