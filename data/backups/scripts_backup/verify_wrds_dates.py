import wrds
import pandas as pd

# Connect to WRDS
db = wrds.Connection(wrds_username='zchen03')

sql1 = "select max(date) as max_date, min(date) as min_date from crsp.dsf"
sql2 = "select count(*) as n_after_2024 from crsp.dsf where date > '2024-12-31'"
sql3 = "select max(date) as max_date_aapl from crsp.dsf where permno = 14593"

with db.connection.engine.connect() as conn:
    from sqlalchemy import text
    
    # Query 1
    res1 = conn.execute(text(sql1)).fetchall()
    print("1) CRSP dsf 全库最大/最小日期:")
    print(f"Max date: {res1[0][0]}, Min date: {res1[0][1]}\n")
    
    # Query 2
    res2 = conn.execute(text(sql2)).fetchall()
    print("2) 2025 年之后的记录数 (n_after_2024):")
    print(f"Count: {res2[0][0]}\n")
    
    # Query 3
    res3 = conn.execute(text(sql3)).fetchall()
    print("3) AAPL (permno=14593) 的最大日期:")
    print(f"Max date: {res3[0][0]}\n")

db.close()
