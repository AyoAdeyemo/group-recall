
import polars as pl

df = pl.read_csv(
    "data/processed/whatsapp_messages.csv",
    try_parse_dates=True
)

# Inspect dataset structure
print(df.schema)

# Count messages per participant
sender_stats = (
    df.group_by("sender")
      .agg(
          pl.len().alias("message_count")
      )
      .sort("message_count", descending=True)
)

print(sender_stats)

# Identify media placeholders
media_messages = df.filter(
    pl.col("message_type") == "media_placeholder"
)

print(media_messages)
