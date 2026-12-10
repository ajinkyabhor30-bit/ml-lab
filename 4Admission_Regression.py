# Lab-4: Graduate Admission Prediction - Linear Regression
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

DATA = r""
df = pd.read_csv(f"{DATA}/Admission_Predict.csv")
df.columns = df.columns.str.strip()          # fixes 'LOR ', 'Chance of Admit '
print("Missing:\n", df.isna().sum(), "\nDuplicates:", df.duplicated().sum())   # 2)
df = df.drop_duplicates().drop(columns=["Serial No."], errors="ignore")        # 3)

features = ["GRE Score", "TOEFL Score", "University Rating", "SOP", "LOR", "CGPA", "Research"]  # 4)
X, y = df[features], df["Chance of Admit"]                                     # 5) target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)  # 6)

model = LinearRegression().fit(X_train, y_train)                               # 7)
y_pred = model.predict(X_test)
print("\nMSE:", mean_squared_error(y_test, y_pred))                            # 8)
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 :", r2_score(y_test, y_pred))

plt.scatter(y_test, y_pred, alpha=0.6)                                         # 9)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual Chance of Admit"); plt.ylabel("Predicted Chance of Admit")
plt.title("Actual vs Predicted Admission Chances"); plt.show()
