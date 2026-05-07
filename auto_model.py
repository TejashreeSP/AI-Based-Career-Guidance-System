import pickle
import matplotlib.pyplot as plt

from data_preprocessing import load_and_process

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load data
X_train, X_test, y_train, y_test, cv = load_and_process()

# Convert for KNN
X_train_knn = X_train.toarray()
X_test_knn = X_test.toarray()

# Models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=3)
}

best_model = None
best_accuracy = 0
best_name = ""

# Store results for comparison graph
model_names = []
accuracies = []

# Train and evaluate
for name, model in models.items():

    if name == "KNN":
        model.fit(X_train_knn, y_train)
        pred = model.predict(X_test_knn)
    else:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    print(name, "Accuracy:", acc)

    model_names.append(name)
    accuracies.append(acc)

    # 📊 Graph for each model
    plt.figure()
    plt.plot(list(y_test), marker='o', label="Actual")
    plt.plot(list(pred), marker='x', label="Predicted")
    plt.title(f"{name} - Actual vs Predicted")
    plt.legend()
    plt.show()

    # Best model selection
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_name = name

# 📊 Comparison Graph (ALL MODELS)
plt.figure()
plt.bar(model_names, accuracies)
plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.show()

# 💾 Save best model
pickle.dump(best_model, open("best_model.pkl", "wb"))
pickle.dump(cv, open("vectorizer.pkl", "wb"))

print("\nBest Model:", best_name)
print("Best Accuracy:", best_accuracy)