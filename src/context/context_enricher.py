
from pathlib import Path

import polars as pl


def enrich_contexts(df: pl.DataFrame) -> pl.DataFrame:
    """
    Convert message-level records into context-level records.

    Each context contains:
    - context_id
    - context_start
    - context_end
    - message_count
    - participants
    - context_text

    Original message records remain unchanged.
    """

    required_columns = {
        "context_id",
        "timestamp",
        "sender",
        "message",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if df.is_empty():
        return pl.DataFrame(
            schema={
                "context_id": pl.String,
                "context_start": df.schema["timestamp"],
                "context_end": df.schema["timestamp"],
                "message_count": pl.UInt32,
                "participants": pl.String,
                "context_text": pl.String,
            }
        )

    if df["context_id"].null_count() > 0:
        raise ValueError("Missing context IDs must be handled before enrichment")

    if df["timestamp"].null_count() > 0:
        raise ValueError("Missing timestamps must be handled before enrichment")

    sort_columns = ["timestamp"]

    if "message_id" in df.columns:
        sort_columns.append("message_id")

    df = df.sort(sort_columns)

    context_records = []

    for context_id, context_df in df.group_by(
        "context_id",
        maintain_order=True,
    ):

        context_id = context_id[0]

        participants = (
            context_df
            .filter(
                pl.col("sender").is_not_null()
                & (pl.col("sender").str.strip_chars() != "")
            )
            ["sender"]
            .unique(maintain_order=True)
            .to_list()
        )

        context_lines = []

        for row in context_df.iter_rows(named=True):

            timestamp = row["timestamp"]
            sender = row["sender"]
            message = row["message"]

            if message is None or not message.strip():
                continue

            timestamp_text = timestamp.strftime("%Y-%m-%d %H:%M")

            if sender is None or not sender.strip():
                sender = "Unknown sender"

            context_lines.append(
                f"[{timestamp_text}] {sender}: {message.strip()}"
            )

        context_records.append(
            {
                "context_id": context_id,
                "context_start": context_df["timestamp"].min(),
                "context_end": context_df["timestamp"].max(),
                "message_count": context_df.height,
                "participants": ", ".join(participants),
                "context_text": "\n".join(context_lines),
            }
        )

    return pl.DataFrame(context_records)


def main():

    input_path = Path(
        "data/processed/whatsapp_messages_with_context.csv"
    )

    output_path = Path(
        "data/processed/whatsapp_contexts.csv"
    )

    df = pl.read_csv(
        input_path,
        try_parse_dates=True,
    )

    contexts_df = enrich_contexts(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    contexts_df.write_csv(output_path)

    print("Context enrichment completed!")
    print(f"Output saved to: {output_path}")

    print("\nContext overview:")
    print(
        contexts_df.select(
            pl.len().alias("total_contexts"),
            pl.col("message_count").sum().alias("total_messages"),
        )
    )

    print("\nSample enriched contexts:")
    print(contexts_df.head(3))


if __name__ == "__main__":
    main()
