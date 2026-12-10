# Lab-11: Temperature Dataset - Predict ANNUAL temperature (Linear Regression)
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

DATA = r""
df = pd.read_csv(f"{DATA}/temperatures_Dataset.csv")                              # 1)
print("Missing values:\n", df.isna().sum())                                       # 2)

months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
df[months + ["ANNUAL"]].hist(bins=15, figsize=(12, 8))                            # 3)
plt.suptitle("Histograms"); plt.tight_layout(); plt.show()
df[months + ["ANNUAL"]].plot(kind="box", figsize=(12, 5))
plt.title("Boxplots"); plt.tight_layout(); plt.show()

X = df[months]                                                                    # 4) JAN-DEC inputs
y = df["ANNUAL"]                                                                  #    ANNUAL target
# YEAR not used as feature; seasonal cols (JAN-FEB etc.) excluded - derived from months
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)  # 5)

model = LinearRegression().fit(X_train, y_train)                                  # 6)
y_pred = model.predict(X_test)                                                    # 7)
print("\nMSE:", mean_squared_error(y_test, y_pred))                               # 8)
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 :", r2_score(y_test, y_pred))

plt.scatter(y_test, y_pred, alpha=0.6)                                            # 9)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual ANNUAL Temperature"); plt.ylabel("Predicted ANNUAL Temperature")
plt.title("Actual vs Predicted Annual Temperature"); plt.show()
