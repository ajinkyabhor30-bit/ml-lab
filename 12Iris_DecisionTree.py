# Lab-12: Iris Dataset - Decision Tree Classification
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)

DATA = r""
# A) iris.csv has NO header row -> header=None and assign names
cols = ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width", "Species"]
df = pd.read_csv(f"{DATA}/iris.csv", header=None, names=cols)
print("Missing values:\n", df.isna().sum())                                       # B

X, y = df.drop(columns=["Species"]), df["Species"]                                # C
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25,         # D) 75/25
                                                    random_state=42, stratify=y)
model = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)             # E)
y_pred = model.predict(X_test)                                                    # F)

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))                    # G)
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred, average='weighted'):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred, average='weighted'):.4f}")
print(f"F1-Score : {f1_score(y_test, y_pred, average='weighted'):.4f}")

sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d",                # H)
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix"); plt.show()
plt.figure(figsize=(14, 6))
plot_tree(model, feature_names=list(X.columns), class_names=list(model.classes_), filled=True)
plt.title("Decision Tree"); plt.show()
