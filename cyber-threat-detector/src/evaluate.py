import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from preprocess import load_data, preprocess

df = load_data("data.csv")

X,y = preprocess(df)

#X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = joblib.load("models/rt_model.pkl")

y_pred = model.predict(X)

print("confusion matrix:")
print(confusion_matrix(y, y_pred))

print("classification report: ")
print(classification_report(y, y_pred))

print("\nAccuracy: ", accuracy_score(y, y_pred))        

#________________________________vizualization_______________________________

# Get probability scores for class 1 (attack)
y_prob = model.predict_proba(X)[:, 1]

# Compute ROC curve
fpr, tpr, thresholds = roc_curve(y, y_prob)

# Compute AUC score
auc_score = roc_auc_score(y, y_prob)

# Plot ROC Curve
plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {auc_score:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--")  # random classifier line
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

print("AUC Score:", auc_score)
