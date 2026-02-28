import wrds
import pandas as pd

db = wrds.Connection(wrds_username='zchen03')

sql = """
select permno, ticker, comnam, namedt, nameenddt
from crsp.stocknames
where comnam like '%BERKSHIRE%' or comnam like '%ALPHABET%'
   or comnam like '%MONDELEZ%' or comnam like '%WALGREEN%'
   or ticker in ('BRK.B', 'BRKB', 'BRK-B', 'BRK', 'GOOGL', 'GOOG', 'MDLZ', 'WBA', 'WAG')
"""

# sqlalchemy connection
with db.connection.engine.connect() as conn:
    from sqlalchemy import text
    result = conn.execute(text(sql))
    rows = result.fetchall()
    cols = result.keys()

df = pd.DataFrame(rows, columns=cols)
print(df.sort_values(['comnam', 'namedt']).to_string())

db.close()
