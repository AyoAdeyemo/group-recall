import polars as pl

df = pl.read_csv(
    "data/processed/whatsapp_messages_normalized.csv"
)

print(
    df.filter(
        pl.col("parse_status") == "sender_unresolved"
    ).select(
        "message_id",
        "sender",
        "message",
        "message_type",
        "parse_status"
    )
)