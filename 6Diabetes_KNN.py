# Lab-6: Diabetes Dataset - K-Nearest Neighbors (KNN Classification)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

DATA = r"D:\Ajinkya\Applications\Downloads\TY MLDL Dataset\TY MLDL Dataset"
df = pd.read_csv(f"{DATA}/diabetes.csv")

# In this dataset, 0 in these columns means missing value -> replace & impute with median
zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[zero_cols] = df[zero_cols].replace(0, pd.NA)
df[zero_cols] = df[zero_cols].fillna(df[zero_cols].median())

X, y = df.drop(columns=["Outcome"]), df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train); X_test = scaler.transform(X_test)

model = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(f"Accuracy   : {acc:.4f}")
print(f"Error Rate : {1 - acc:.4f}")
print(f"Precision  : {precision_score(y_test, y_pred):.4f}")
print(f"Recall     : {recall_score(y_test, y_pred):.4f}")

sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d")
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("KNN Confusion Matrix"); plt.show()
