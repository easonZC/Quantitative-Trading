import wrds
import pandas as pd


def get_wrds_meta(db: wrds.Connection) -> dict:
    """只跑一次：验证关键表/字段是否存在，并返回可用性信息。"""
    libs = db.list_libraries()
    assert "crsp" in libs, "WRDS missing CRSP access"
    assert "comp" in libs, "WRDS missing Compustat access"

    crsp_tables = set(db.list_tables("crsp"))
    assert "dsf" in crsp_tables, "Missing crsp.dsf (daily stock file)"

    # Check stocknames PIT columns
    sn_desc = db.describe_table("crsp", "stocknames")
    sn_cols = set(sn_desc["name"].str.lower())
    assert "namedt" in sn_cols and "nameenddt" in sn_cols, "stocknames missing namedt/nameenddt"

    # linktable
    has_linktable = False
    try:
        _ = db.raw_sql("select * from crsp.ccmxpf_linktable limit 1")
        has_linktable = True
    except Exception:
        has_linktable = False

    # GICS columns in comp.company
    comp_tables = set(db.list_tables("comp"))
    has_company = "company" in comp_tables
    gics_cols = []
    if has_company:
        c_desc = db.describe_table("comp", "company")
        c_cols = set(c_desc["name"].str.lower())
        for c in ["gsector", "gind", "ggroup", "gsubind"]:
            if c in c_cols:
                gics_cols.append(c)

    meta = {
        "has_linktable": has_linktable,
        "has_company": has_company,
        "gics_cols": gics_cols,
    }
    print("WRDS meta:", meta)
    return meta


def fetch_wrds_daily_for_tickers(
    db: wrds.Connection,
    meta: dict,
    tickers: list[str],
    start_date: str,
    end_date: str,
    linktype_filter: tuple[str, ...] = ("LC", "LU"),
) -> pd.DataFrame:
    """
    拉 WRDS 日频：dsf + PIT ticker->permno + mktcap + (可选) gvkey + GICS.
    返回粒度：date x ticker（未过滤 membership，仅按日期范围+tickers）。
    """
    tickers_sql = ",".join([f"'{t}'" for t in tickers])
    linktype_sql = ",".join([f"'{x}'" for x in linktype_filter])

    want_gics = meta["has_linktable"] and meta["has_company"] and set(meta["gics_cols"]) == {"gsector", "gind", "ggroup", "gsubind"}

    if want_gics:
        sql = f"""
        with sn as (
            select permno, ticker, comnam, siccd, namedt, nameenddt
            from crsp.stocknames
            where ticker in ({tickers_sql})
        ),
        dsf_pit as (
            select
                d.permno, d.date, d.prc, d.ret, d.vol, d.shrout,
                abs(d.prc) * d.shrout * 1000 as mktcap,
                s.ticker, s.comnam, s.siccd,
                row_number() over (
                    partition by s.ticker, d.date
                    order by s.namedt desc
                ) as rn_sn
            from crsp.dsf d
            join sn s
              on s.permno = d.permno
             and s.namedt <= d.date and d.date <= s.nameenddt
            where d.date between '{start_date}' and '{end_date}'
        ),
        link_candidates as (
            select
                gvkey,
                lpermno as permno,
                linkdt,
                coalesce(linkenddt, '9999-12-31'::date) as linkenddt,
                linktype,
                linkprim
            from crsp.ccmxpf_linktable
            where lpermno is not null
              and linkprim in ('P','C')
              and linktype in ({linktype_sql})
        ),
        link_best as (
            select
                p.ticker, p.date, lc.gvkey,
                row_number() over (
                    partition by p.ticker, p.date
                    order by
                        case when lc.linkprim='P' then 0 else 1 end,
                        lc.linkdt desc
                ) as rn_link
            from dsf_pit p
            left join link_candidates lc
              on lc.permno = p.permno
             and lc.linkdt <= p.date and p.date <= lc.linkenddt
            where p.rn_sn = 1
        )
        select
            p.date, p.ticker, p.permno, p.comnam,
            p.prc, p.ret, p.vol, p.shrout, p.mktcap,
            p.siccd,
            lb.gvkey,
            c.gsector, c.gind, c.ggroup, c.gsubind,
            case
              when c.gsector is not null then 'GICS'
              when p.siccd is not null then 'SIC'
              else 'NONE'
            end as industry_source
        from dsf_pit p
        left join link_best lb
          on lb.ticker = p.ticker and lb.date = p.date and lb.rn_link = 1
        left join comp.company c
          on c.gvkey = lb.gvkey
        where p.rn_sn = 1
        order by p.ticker, p.date
        """
    else:
        # fallback: 没有 linktable/GICS 权限时，仍输出 dsf + PIT + mktcap + siccd
        sql = f"""
        with sn as (
            select permno, ticker, comnam, siccd, namedt, nameenddt
            from crsp.stocknames
            where ticker in ({tickers_sql})
        ),
        dsf_pit as (
            select
                d.permno, d.date, d.prc, d.ret, d.vol, d.shrout,
                abs(d.prc) * d.shrout * 1000 as mktcap,
                s.ticker, s.comnam, s.siccd,
                row_number() over (
                    partition by s.ticker, d.date
                    order by s.namedt desc
                ) as rn_sn
            from crsp.dsf d
            join sn s
              on s.permno = d.permno
             and s.namedt <= d.date and d.date <= s.nameenddt
            where d.date between '{start_date}' and '{end_date}'
        )
        select
            date, ticker, permno, comnam,
            prc, ret, vol, shrout, mktcap,
            siccd,
            'SIC' as industry_source
        from dsf_pit
        where rn_sn = 1
        order by ticker, date
        """

    df = db.raw_sql(sql, date_cols=["date"])
    df["ticker"] = df["ticker"].astype(str).str.upper()
    return df


def build_wrds_features_for_sp100_membership(
    membership_path: str = "data/base/sp100_constituents_history.parquet",
    out_path: str = "data/base/wrds_sp100_daily_features.parquet",
    batch_size: int = 50,
) -> pd.DataFrame:
    """
    输入：membership（日度全量成分股，列：date,ticker）
    输出：同粒度(date,ticker)的 WRDS 特征表：
         mktcap + GICS/SIC + prc/ret/vol/shrout + permno/gvkey等
    """
    membership = pd.read_parquet(membership_path)
    # 丢掉不能被 CRSP 识别且在回测不关心的标的 (FOXA.FOX 等)
    membership = membership[membership["ticker"] != "FOXA.FOX"]
    assert {"date", "ticker"}.issubset(membership.columns)

    # =============== WRDS CRSP Ticker 映射表 ====================
    # 比如我们 membership 要的是现代的 BRK.B, 但 CRSP (1996~2024) 名字叫 BRK
    # GOOGL 在 2004~2014 叫 GOOG (permno 90319)
    # WBA (2014末改名) 在 1968~2014 叫 WAG (permno 19502)
    # 我们用字典做临时转化，从 WRDS 抓下后，再硬拉回我们自己的名字
    wrds_ticker_map = {
        "BRK.B": ["BRK", "BRK-B", "BRKB"],
        "GOOGL": ["GOOG", "GOOGL"], # both 90319
        "WBA": ["WAG", "WBA"],
        "MDLZ": ["MDLZ"], # MDLZ has correct ticker
    }
    
    # 逆向生成 CRSP ticker 集合（也就是发送给 SQL 查询的超级合集）
    membership["ticker"] = membership["ticker"].astype(str).str.upper()
    membership = membership.drop_duplicates(["date", "ticker"]).sort_values(["date", "ticker"])

    start_date = membership["date"].min().strftime("%Y-%m-%d")
    start_date = membership["date"].min().strftime("%Y-%m-%d")
    end_date = membership["date"].max().strftime("%Y-%m-%d")
    all_original_tickers = sorted(membership["ticker"].unique().tolist())
    
    # 构建发给 WRDS API 的去重版 search_tickers (把 alias 全部展开进去)
    search_tickers_set = set(all_original_tickers)
    for orig, aliases in wrds_ticker_map.items():
        if orig in search_tickers_set:
            search_tickers_set.update(aliases)
    
    all_search_tickers = sorted(list(search_tickers_set))

    print("Membership rows:", len(membership))
    print("Unique original tickers:", len(all_original_tickers))
    print("Unique search tickers (with alias):", len(all_search_tickers))
    print("Date range:", start_date, "->", end_date)

    db = wrds.Connection(wrds_username="zchen03")
    meta = get_wrds_meta(db)

    dfs = []
    for i in range(0, len(all_search_tickers), batch_size):
        tickers_batch = all_search_tickers[i : i + batch_size]
        
        print(f"\nBatch {i//batch_size + 1}/{(len(all_search_tickers)-1)//batch_size + 1}: search_tickers={len(tickers_batch)}")

        wrds_df = fetch_wrds_daily_for_tickers(
            db=db,
            meta=meta,
            tickers=tickers_batch,
            start_date=start_date,
            end_date=end_date,
        )

        # =============== 逆向洗回我们的 Ticker 命名 ====================
        # 因为 WRDS 可能吐出的是 'BRK' 而我们需要跟 membership 里的 'BRK.B' 去 join
        # 所以我们需要把 wrds_df['ticker'] 重新覆盖写回 original_ticker
        # 对于同一个 original，可能会有多个 wrds 吐出的 ticker (WAG, WBA)，我们要把它们拍扁变成同一个 WBA
        
        # 建立逆向映射字典 (从 alias -> original)
        inv_map = {}
        for orig, aliases in wrds_ticker_map.items():
            for a in aliases:
                inv_map[a] = orig
        
        wrds_df["wrds_raw_ticker"] = wrds_df["ticker"] # 保留查出来原样以备 debug
        wrds_df["ticker"] = wrds_df["ticker"].replace(inv_map) # 把 BRK, WAG 替换回 BRK.B, WBA
        
        # 考虑到某些奇葩日子，比如它吐出了 GOOG 和 GOOGL 冲突了同一个 date 的情况？（极少，但保险起见去重）
        wrds_df = wrds_df.drop_duplicates(subset=["date", "ticker"])
        
        # 获取我们这批关心的 target original tickers 
        # (即把这批 alias 映射回原本后的 ticker 集合，如果在 membership 里存在我们就保留)
        target_origs = list(set([inv_map.get(t, t) for t in tickers_batch]))
        
        mem_batch = membership[membership["ticker"].isin(target_origs)][["date", "ticker"]]
        
        # Inner join 保留真正有效天数
        out_batch = wrds_df.merge(mem_batch, on=["date", "ticker"], how="inner")
        dfs.append(out_batch)

        # quick sanity per batch
        print("  wrds rows:", len(wrds_df), "-> kept:", len(out_batch))

    out = pd.concat(dfs, ignore_index=True).sort_values(["date", "ticker"])

    # ---- Global sanity checks ----
    print("\n[Sanity] Output rows:", len(out), "membership rows:", len(membership))
    if len(out) != len(membership):
        # 找缺失的 membership 组合
        missing = membership.merge(out[["date", "ticker"]].drop_duplicates(), on=["date", "ticker"], how="left", indicator=True)
        missing = missing[missing["_merge"] == "left_only"].drop(columns=["_merge"])
        print("[Sanity] Missing membership keys:", len(missing))
        print(missing.head(20))

    if "mktcap" in out.columns:
        print("[Sanity] mktcap top 5:")
        print(out[["date", "ticker", "mktcap"]].sort_values("mktcap", ascending=False).head(5))

    if "industry_source" in out.columns:
        print("[Sanity] industry_source counts:")
        print(out["industry_source"].value_counts(dropna=False))

    # Save
    out.to_parquet(out_path, index=False)
    print("Saved:", out_path)

    return out


if __name__ == "__main__":
    build_wrds_features_for_sp100_membership()