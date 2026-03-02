import pandas as pd
import numpy as np

def create_merged_macro_features():
    print("Loading data...")
    # 1. Load FRED data
    fred_df = pd.read_parquet("data/base/macro_features.parquet")
    # Reset index to make DATE a column, then rename it to match
    fred_df = fred_df.reset_index()
    fred_df.rename(columns={'DATE': 'date'}, inplace=True)
    # Ensure date is datetime
    fred_df['date'] = pd.to_datetime(fred_df['date'])
    
    # 2. Load OEX data
    oex_df = pd.read_parquet("data/features/macro/benchmark_oex.parquet")
    oex_df['date'] = pd.to_datetime(oex_df['date'])
    
    print("Calculating OEX indicators...")
    # Calculate daily log return
    # Since we have adj_close, log return is ln(Close_t / Close_{t-1})
    oex_df['oex_log_return_1d'] = np.log(oex_df['adj_close'] / oex_df['adj_close'].shift(1))
    
    # Calculate 20-day momentum
    # Momentum = (Close_t / Close_{t-20}) - 1
    oex_df['oex_mom_20d'] = (oex_df['adj_close'] / oex_df['adj_close'].shift(20)) - 1
    
    # Calculate 60-day momentum
    # Momentum = (Close_t / Close_{t-60}) - 1
    oex_df['oex_mom_60d'] = (oex_df['adj_close'] / oex_df['adj_close'].shift(60)) - 1
    
    # Keep only target columns from OEX
    oex_subset = oex_df[['date', 'oex_log_return_1d', 'oex_mom_20d', 'oex_mom_60d']].copy()
    
    print("Merging features...")
    # Merge using an inner join or left join on the OEX trading days
    # (Since FRED includes holidays sometimes but OEX only has trading days, merging on OEX dates is usually cleaner for trading)
    merged_df = pd.merge(oex_subset, fred_df, on='date', how='left')
    
    # Clean up any potential NaNs from the merge / shift operations
    merged_df.ffill(inplace=True)
    merged_df.bfill(inplace=True) # Backfill for the first 60 days of momentum
    
    # Reorder columns to match documentation
    merged_df = merged_df[['date', 'oex_log_return_1d', 'VIX', 'T10Y2Y', 'oex_mom_20d', 'oex_mom_60d']]
    
    print("Sample of final merged data:")
    print(merged_df.head(65).tail())
    print("\nShape:", merged_df.shape)
    
    import os
    os.makedirs("data/features/macro", exist_ok=True)
    
    # Save the output
    save_path = "data/features/macro/merged_macro_features.parquet"
    merged_df.to_parquet(save_path, index=False)
    print(f"\nSaved successfully to {save_path}")

if __name__ == "__main__":
    create_merged_macro_features()
