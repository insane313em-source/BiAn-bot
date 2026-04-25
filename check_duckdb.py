import duckdb

con = duckdb.connect()

print(con.execute("""
SELECT
  symbol,
  min(ts) AS start_ts,
  max(ts) AS end_ts,
  count(*) AS rows
FROM read_parquet('data/raw/spot_perp/perp_quotes_*.parquet')
GROUP BY symbol
ORDER BY symbol
""").df())

print(con.execute("""
SELECT *
FROM read_parquet('data/raw/spot_perp/perp_quotes_*.parquet')
ORDER BY ts DESC
LIMIT 10
""").df())
print(con.execute("""
SELECT
  symbol,
  min(ts) AS start_ts,
  max(ts) AS end_ts,
  count(*) AS rows
FROM read_parquet('data/raw/spot_perp/perp_klines_1m_*.parquet')
GROUP BY symbol
ORDER BY symbol
""").df())

print(con.execute("""
SELECT *
FROM read_parquet('data/raw/spot_perp/perp_klines_1m_*.parquet')
ORDER BY ts DESC
LIMIT 10
""").df())
