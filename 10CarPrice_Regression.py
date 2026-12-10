# Lab-10: Car Price Prediction - Linear Regression
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

DATA = r"D:\Ajinkya\Applications\Downloads\TY MLDL Dataset\TY MLDL Dataset"
df = pd.read_csv(f"{DATA}/CarPrice_Dataset.csv")                                  # A
print("Missing values:\n", df.isna().sum())

num_cols = df.select_dtypes(include="number").columns.tolist()                    # B
cat_cols = [c for c in df.columns if c not in num_cols]
print("Numerical:", num_cols)
print("Categorical:", cat_cols)

df = df.drop(columns=["car_ID", "CarName"], errors="ignore")                     # IDs / free text
df = pd.get_dummies(df, columns=[c for c in cat_cols if c not in ("car_ID", "CarName")],
                    drop_first=True).astype(float)                               # C) encoding
df = df.select_dtypes(include="number").fillna(df.select_dtypes(include="number").median())

X, y = df.drop(columns=["price"]), df["price"]                                   # D) target = price
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)  # E

model = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)  # F)
y_pred = model.predict(X_test)
print("\nMSE:", mean_squared_error(y_test, y_pred))                                # G)
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 :", r2_score(y_test, y_pred))

plt.scatter(y_test, y_pred, alpha=0.6)                                             # H)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual Price"); plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices"); plt.show()
