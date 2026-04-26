import pandas as pd
df = pd.read_csv("Group5_Generalization.csv")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Bankrupt counts: {df['Bankrupt?'].value_counts().to_dict()}")
print(f"Index range: {df['Index'].min()} to {df['Index'].max()}")
print(f"First 5 rows:\n{df.head()}")