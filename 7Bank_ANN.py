# Lab-7: Bank Customer Churn Prediction using ANN
# ANN is implemented with sklearn MLPClassifier (same feed-forward network as Keras:
# input -> hidden layers -> output) so the code runs without tensorflow installed.
# A Keras version is given in the comment block at the end.

import warnings
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA = r""
df = pd.read_csv(f"{DATA}/Churn_Modelling.csv")                                  # 1)
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])                     # 2) id/text cols
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)        # encode categorical

X, y = df.drop(columns=["Exited"]), df["Exited"]                                 # 3) target = Exited
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20,        # 4) 80/20
                                                    random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train); X_test = scaler.transform(X_test)

# 5) Build ANN: input layer -> hidden (64, 32) -> output layer
model = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                      max_iter=1, warm_start=True, random_state=42)

# 6) Train epoch-by-epoch (like Keras history) to record train/val accuracy & loss
train_acc, val_acc, losses = [], [], []
for epoch in range(30):
    model.fit(X_train, y_train)
    model.max_iter += 1
    train_acc.append(model.score(X_train, y_train))
    val_acc.append(model.score(X_test, y_test))
    losses.append(model.loss_)

y_pred = model.predict(X_test)                                                  # 7)
print("Accuracy:", accuracy_score(y_test, y_pred))                              # 8)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

epochs = range(1, 31)                                                            # 9) plots
plt.plot(epochs, train_acc, label="Train"); plt.plot(epochs, val_acc, label="Validation")
plt.ylabel("Accuracy"); plt.xlabel("Epochs"); plt.title("Accuracy"); plt.legend(); plt.show()
plt.plot(epochs, losses, label="Training Loss")
plt.ylabel("Loss"); plt.xlabel("Epochs"); plt.title("Loss"); plt.legend(); plt.show()
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d")
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix"); plt.show()

# --- Keras alternative (if tensorflow is installed) ---
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense
# ann = Sequential([Dense(64, activation="relu", input_shape=(X_train.shape[1],)),
#                   Dense(32, activation="relu"), Dense(1, activation="sigmoid")])
# ann.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
# history = ann.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=30, batch_size=32)
# print(accuracy_score(y_test, ann.predict(X_test) > 0.5))
