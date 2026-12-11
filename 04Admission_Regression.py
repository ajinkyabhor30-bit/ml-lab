import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv("Admission_Predict.csv")
df.columns = df.columns.str.strip()
df = df.drop(columns=['Serial No.'], errors='ignore').drop_duplicates()

print("Missing Values:\n", df.isnull().sum())

cols = ['GRE Score', 'TOEFL Score', 'University Rating', 'SOP', 'LOR',
        'CGPA', 'Research']

data = df[cols + ['Chance of Admit']].dropna()
X, y = data[cols], data['Chance of Admit']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, pred))
print("MAE:", mean_absolute_error(y_test, pred))
print("R2:", r2_score(y_test, pred))

plt.scatter(y_test, pred)
plt.xlabel("Actual Admission Chance")
plt.ylabel("Predicted Admission Chance")
plt.show()
