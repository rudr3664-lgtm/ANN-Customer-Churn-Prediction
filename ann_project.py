# ==========================================
# ANN CUSTOMER CHURN PREDICTION PROJECT
# ==========================================


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout


df = pd.read_csv("Churn_Modelling.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())


df = df.drop(
    ["CustomerId", "Surname"],
    axis=1
)

df = pd.get_dummies(
    df,
    columns=["Geography", "Gender"],
    drop_first=True,
    dtype=int
)

X = df.drop("Churn", axis=1)

y = df["Churn"]

print(X.head())
print(y.head())

print("Input shape:", X.shape)
print("Output shape:", y.shape)



X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)




model = Sequential([

    Dense(64, activation="relu",
          input_shape=(X_train.shape[1],)),

    Dropout(0.2),

    Dense(32, activation="relu"),

    Dense(16, activation="relu"),

    Dense(1, activation="sigmoid")

])

model.summary()
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)


loss, accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy:", accuracy)
print("Test Loss:", loss)


predictions = model.predict(X_test[:10])

for i in range(10):

    predicted = int(predictions[i][0] >= 0.5)

    print("Predicted:", predicted)
    print("Actual:", y_test.iloc[i])
y_pred = (model.predict(X_test) >= 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("ANN Confusion Matrix")
plt.show()


print(classification_report(y_test, y_pred))



plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])

plt.title("ANN Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.legend(["Training", "Validation"])
plt.show()


model.save("ANN_Churn_Model.keras")

print("Model saved successfully!")