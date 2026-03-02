import pandas as pd
import sys

print("Loading data...")
df = pd.read_parquet('data/base/sp100_constituents_history.parquet')

with open('parquet_stats.txt', 'w') as f:
    f.write(f"Total Rows: {len(df)}\n")
    f.write(f"Min Date: {df['date'].min()}\n")
    f.write(f"Max Date: {df['date'].max()}\n")
    f.write(f"Total Unique Dates: {df['date'].nunique()}\n")
    f.write(f"\nSample data:\n{df.head().to_string()}\n")
    
print("Done writing to parquet_stats.txt")
