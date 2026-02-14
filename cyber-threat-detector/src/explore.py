import pandas as pd

df = pd.read_csv("data.csv")
print(df.head())
print("shape:", df.shape)
print("columns", df.columns)
print("data types", df.dtypes)

print("missing values")
print(df.isnull().sum())
