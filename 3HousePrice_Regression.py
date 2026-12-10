# Lab-3: House Price Prediction - Linear Regression
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

DATA = r""
df = pd.read_csv(f"{DATA}/House Price_dataset.csv")
df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
print("Missing values:\n", df.isna().sum())                             # 1)
df = df.dropna()

print("\nCorrelation (size vs price):", df["size"].corr(df["price"]))   # 2)
plt.scatter(df["size"], df["price"], alpha=0.4)
plt.xlabel("House Size"); plt.ylabel("Price"); plt.title("Size vs Price"); plt.show()

features = ["beds", "baths", "size", "zip_code"]                         # 3)
X, y = df[features], df["price"]                                         # 4) target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)  # 5)

model = LinearRegression().fit(X_train, y_train)                         # 6)
y_pred = model.predict(X_test)
print("\nMSE:", mean_squared_error(y_test, y_pred))                      # 7)
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 :", r2_score(y_test, y_pred))

plt.scatter(y_test, y_pred, alpha=0.4)                                   # 8)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual Price"); plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices"); plt.show()
