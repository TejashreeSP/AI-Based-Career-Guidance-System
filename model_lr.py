from data_preprocessing import load_and_process
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

X_train, X_test, y_train, y_test, cv = load_and_process()

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)
print("Logistic Regression Accuracy:", accuracy)

# GRAPH
plt.figure()
plt.plot(list(y_test), marker='o', label="Actual")
plt.plot(list(pred), marker='x', label="Predicted")
plt.title("Logistic Regression - Actual vs Predicted")
plt.legend()
plt.show()