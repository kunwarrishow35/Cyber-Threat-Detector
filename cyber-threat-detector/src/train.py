import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from preprocess import load_data, preprocess

df = load_data("data.csv")

X,y = preprocess(df)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")

model.fit(X_train, y_train)

joblib.dump(model, "models/rt_model.pkl")

print("Model trained and saved successfully!!!")
