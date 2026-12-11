import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv("temperatures_Dataset.csv")
df.columns = df.columns.str.strip().str.upper()

print("Missing Values:\n", df.isnull().sum())

cols = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN',
        'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']

# Histograms and Boxplots
df[cols].hist(figsize=(10, 8))
plt.tight_layout()
plt.show()

df[cols].plot(kind='box')
plt.show()

# Select features and target
data = df[cols + ['ANNUAL']].dropna()
X, y = data[cols], data['ANNUAL']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, pred))
print("MAE:", mean_absolute_error(y_test, pred))
print("R2:", r2_score(y_test, pred))

plt.scatter(y_test, pred)
plt.xlabel("Actual Temperature")
plt.ylabel("Predicted Temperature")
plt.show()
