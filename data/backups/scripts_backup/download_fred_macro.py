import pandas as pd
import pandas_datareader.data as web
import datetime
import os

def download_fred_data():
    start = datetime.datetime(2011, 1, 3)
    end = datetime.datetime(2026, 2, 20)
    
    # FRED 的标志符号:
    # VIXCLS = CBOE Volatility Index: VIX
    # T10Y2Y = 10-Year Treasury Constant Maturity Minus 2-Year Treasury Constant Maturity
    series_ids = ['VIXCLS', 'T10Y2Y']
    
    print(f"开始从 FRED 获取数据，时间区间: {start.date()} 到 {end.date()}...")
    try:
        df = web.DataReader(series_ids, 'fred', start, end)
        
        # 重命名列名，使其更清晰易读
        df.rename(columns={'VIXCLS': 'VIX', 'T10Y2Y': 'T10Y2Y'}, inplace=True)
        
        # 处理可能的缺失值 (前向填充，因为宏观数据在节假日可能没有更新)
        df.ffill(inplace=True)
        
        print("\n数据获取成功！前5条数据如下:")
        print(df.head())
        print("\n数据获取成功！后5条数据如下:")
        print(df.tail())
        
        # 确保目录存在
        os.makedirs('data/base', exist_ok=True)
        
        # 存为 csv 或 parquet
        save_path = 'data/base/macro_features.parquet'
        df.to_parquet(save_path)
        print(f"\n已成功将宏观数据保存至: {save_path}")
        
    except Exception as e:
        print(f"获取数据失败，错误信息: {e}")
        print("请检查网络连接或是否安装了 pandas-datareader (pip install pandas-datareader)")

if __name__ == "__main__":
    download_fred_data()
