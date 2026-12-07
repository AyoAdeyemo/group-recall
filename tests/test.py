import polars as pl

df = pl.read_csv(
    "data/processed/retrieval_messages.csv",
    try_parse_dates=True
)

print(df.shape)
print(df.head(10))
print(df.group_by("parse_status").len())