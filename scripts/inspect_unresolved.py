import polars as pl

df = pl.read_csv(
    r"C:\Users\Ayobami Adeyemo\Downloads\RAG_Project\group_recall\group-recall\data\processed\whatsapp_messages_normalized.csv"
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