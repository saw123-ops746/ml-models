from common import data, df
print(df.head()); print(df.shape); print(df.columns.tolist())
print(df.isnull().sum()); print(df["species"].value_counts()); print(df.describe().round(2))
