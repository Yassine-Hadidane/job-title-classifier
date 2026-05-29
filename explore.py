import pandas as pd

df = pd.read_csv("job_descriptions.csv")

print(df.shape)
print(df.columns.tolist())
print(df.head(3))
print(df["Job Title"].value_counts().head(10))
print(df["skills"].head(5))