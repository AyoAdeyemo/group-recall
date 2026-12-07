import polars as pl

df = pl.read_csv(
    r"C:\Users\Ayobami Adeyemo\Downloads\RAG_Project\group_recall\group-recall\data\processed\whatsapp_messages_with_context.csv",
    try_parse_dates=True,
)

for context_id in df["context_id"].unique(maintain_order=True):

    context = (
        df.filter(pl.col("context_id") == context_id)
        .sort("timestamp")
    )

    print(f"\n{'=' * 70}")
    print(f"{context_id} | {context.height} messages")
    print("=" * 70)

    for row in context.iter_rows(named=True):
        sender = row["sender"] or "Unknown sender"

        print(
            f"{row['timestamp'].strftime('%H:%M')} "
            f"| {sender}: {row['message']}"
        )