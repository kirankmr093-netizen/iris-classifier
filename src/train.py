

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

import argparse

parser = argparse.ArgumentParser(...)
parser.add_argument("--test-size",    type=float, default=0.2)
parser.add_argument("--random-state", type=int,   default=42)
args = parser.parse_args()


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)


iris = load_iris()
X, y = iris.data, iris.target
class_names = iris.target_names



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
)



model = DecisionTreeClassifier(random_state=args.random_state)
model.fit(X_train, y_train)
print("Model training complete.")


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy : {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=class_names))


cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    ax=ax,
)
ax.set_title("Confusion Matrix – Iris Classifier", fontsize=13, pad=12)
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
plt.tight_layout()

cm_path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
fig.savefig(cm_path, dpi=150)
plt.close(fig)
print(f"\nConfusion matrix saved → {cm_path}")

model_path = os.path.join(OUTPUTS_DIR, "model.joblib")
joblib.dump(model, model_path)
print(f"Trained model saved    → {model_path}")
