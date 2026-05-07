from data_preprocessing import load_and_process
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

X_train, X_test, y_train, y_test, cv = load_and_process()

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)
print("Random Forest Accuracy:", accuracy)

# GRAPH
plt.figure()
plt.plot(list(y_test), marker='o', label="Actual")
plt.plot(list(pred), marker='x', label="Predicted")
plt.title("Random Forest - Actual vs Predicted")
plt.legend()
plt.show()