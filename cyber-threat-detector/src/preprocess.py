import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(path):
    return pd.read_csv(path)

def preprocess(df):
    df = df.copy()

    df["label"] = df["label"].apply(lambda x: 0 if x == "normal" else 1)

    for col in df.select_dtypes(include="object"):
        if col != "label":
             le = LabelEncoder()
             df[col]= le.fit_transform(df[col])

       

    X = df.drop("label", axis=1)
    y = df["label"]

    return X,y

