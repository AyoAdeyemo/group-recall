
from pathlib import Path

import polars as pl


DEFAULT_GAP_MINUTES = 30


def assign_context_ids(
    df: pl.DataFrame,
    gap_minutes: int = DEFAULT_GAP_MINUTES,
) -> pl.DataFrame:
    """
    Assign chronological context IDs to WhatsApp messages.

    A new context starts when the time gap between
    consecutive messages exceeds gap_minutes.

    Original message records are preserved.
    """

    if gap_minutes < 0:
        raise ValueError("gap_minutes cannot be negative")

    if df.is_empty():
        return df.with_columns(
            pl.Series("context_id", [], dtype=pl.String)
        )

    if "timestamp" not in df.columns:
        raise ValueError("DataFrame must contain a timestamp column")

    if df["timestamp"].null_count() > 0:
        raise ValueError(
            "Missing timestamps must be handled before context grouping"
        )

    # Chronological ordering
    df = df.sort("timestamp")

    context_ids = []
    context_number = 0
    previous_timestamp = None

    for row in df.iter_rows(named=True):

        current_timestamp = row["timestamp"]

        # First message starts the first context
        if previous_timestamp is None:
            context_number += 1

        else:
            time_difference = (
                current_timestamp - previous_timestamp
            )

            gap = time_difference.total_seconds() / 60

            # Start a new context when the gap exceeds the threshold
            if gap > gap_minutes:
                context_number += 1

        context_ids.append(
            f"CTX_{context_number:04d}"
        )

        previous_timestamp = current_timestamp

    return df.with_columns(
        pl.Series(
            "context_id",
            context_ids,
            dtype=pl.String,
        )
    )


def main():

    input_path = Path(
        r"C:\Users\Ayobami Adeyemo\Downloads\RAG_Project\group_recall\group-recall\data\processed\whatsapp_messages_normalized.csv"
    )

    output_path = Path(
        r"C:\Users\Ayobami Adeyemo\Downloads\RAG_Project\group_recall\group-recall\data\processed\whatsapp_messages_with_context.csv"
    )

    df = pl.read_csv(
        input_path,
        try_parse_dates=True,
    )

    context_df = assign_context_ids(
        df,
        gap_minutes=DEFAULT_GAP_MINUTES,
    )

    context_df.write_csv(output_path)

    print("Context preparation completed!")
    print(f"Output saved to: {output_path}")

    print("\nContext distribution:")

    summary = (
        context_df
        .group_by("context_id")
        .agg(
            pl.len().alias("message_count"),
            pl.col("timestamp").min().alias("context_start"),
            pl.col("timestamp").max().alias("context_end"),
        )
        .sort("context_start")
    )

    print(summary)

    print("\nTotal contexts:", summary.height)


if __name__ == "__main__":
    main()
