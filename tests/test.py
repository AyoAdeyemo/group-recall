import polars as pl

df = pl.read_csv(
    "data/processed/whatsapp_messages_with_context.csv",
    try_parse_dates=True
)

print(df.schema)
print(df.head(5))
print(df.group_by("message_type").len())