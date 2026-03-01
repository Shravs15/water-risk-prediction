import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
data = pd.read_csv("dataset.csv")

# Handle missing values
data.fillna(data.mean(), inplace=True)

# Features and Target
X = data.drop("Potability", axis=1)
y = data["Potability"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model

model = RandomForestClassifier()
model.fit(X_train, y_train)

# Check accuracy
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

with open("accuracy.txt", "w") as f:
    f.write(str(round(accuracy * 100, 2)))

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Confusion matrix
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("static/confusion_matrix.png")
# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model Trained & Saved Successfully")
import matplotlib.pyplot as plt

# Get feature importance
importances = model.feature_importances_
feature_names = X.columns

# Plot graph
plt.figure()
plt.bar(feature_names, importances)
plt.xticks(rotation=90)
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("static/feature_importance.png")