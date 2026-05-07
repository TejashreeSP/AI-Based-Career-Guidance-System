from data_preprocessing import load_and_process
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

X_train, X_test, y_train, y_test, cv = load_and_process()

# Convert for KNN
X_train = X_train.toarray()
X_test = X_test.toarray()

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)
print("KNN Accuracy:", accuracy)

# GRAPH
plt.figure()
plt.plot(list(y_test), marker='o', label="Actual")
plt.plot(list(pred), marker='x', label="Predicted")
plt.title("KNN - Actual vs Predicted")
plt.legend()
plt.show()