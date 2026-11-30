import os

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

d = load_iris()
X = d.data
y = d.target

print("Number of samples: ", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names: ", d.feature_names)
print("Class names: ", d.target_names)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))


model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("\nActual vs predicted (first 10 samples):")
for actual, pred in zip(y_test[:10], y_pred[:10], strict=True):
    print(f"{d.target_names[actual]:} -> {d.target_names[pred]}")


accuracy = accuracy_score(y_test, y_pred)
print("Evaluation")
print(f"Test Accuracy: {accuracy:.4f}")

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion matrix (rows = actual, columns = predicted):")
print("Classes:", d.target_names)
print(cm)

correct = cm.trace()
incorrect = cm.sum() - correct
print(f"\nCorrect predictions: {correct}")
print(f"Incorrect predictions: {incorrect}")


def plot_confusion_matrix(cm, title, filename):
    plt.figure(figsize=(4, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        linewidths=1,
        linecolor="white",
        square=True,
        xticklabels=d.target_names,
        yticklabels=d.target_names,
    )
    plt.title(title)
    plt.xlabel("Predicted class", fontsize=11)
    plt.ylabel("Actual class", fontsize=11)
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()


plot_confusion_matrix(cm, "Confusion Matrix", "confusion_matrix.png")


joblib.dump(model, "model.joblib")
print("model.joblib exists:", os.path.exists("model.joblib"))


loaded_model = joblib.load("model.joblib")
y_pred_loaded = loaded_model.predict(X_test)
loaded_accuracy = accuracy_score(y_test, y_pred_loaded)

print(f"Original model accuracy: {accuracy:.4f}")
print(f"Loaded model accuracy:  {loaded_accuracy:.4f}")
print("Same predictions:", (y_pred == y_pred_loaded).all())


cm = confusion_matrix(y_test, y_pred_loaded)
print("\nConfusion matrix (rows = actual, columns = predicted):")
print("Classes:", d.target_names)
print(cm)

correct = cm.trace()
incorrect = cm.sum() - correct
print(f"\nCorrect predictions: {correct}")
print(f"Incorrect predictions: {incorrect}")


plot_confusion_matrix(cm, "Confusion Matrix (loaded model)", "confusion_matrix_loaded.png")