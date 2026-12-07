
from pathlib import Path
import polars as pl


RETRIEVAL_COLUMNS = [
    "message_id",
    "timestamp",
    "sender",
    "message",
    "context_id",
    "source_line",
    "is_edited",
    "parse_status",
]


def build_retrieval_dataset(
    df: pl.DataFrame,
) -> pl.DataFrame:
    """
    Prepare eligible conversational messages for retrieval.

    Original archive records are not modified.
    Only text messages with non-empty content are selected.
    """

    required_columns = [
        "message_id",
        "timestamp",
        "sender",
        "message",
        "context_id",
        "source_line",
        "is_edited",
        "parse_status",
        "message_type",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    retrieval_df = (
        df.filter(
            (pl.col("message_type") == "text")
            & pl.col("message").is_not_null()
            & (pl.col("message").str.strip_chars() != "")
        )
        .select(RETRIEVAL_COLUMNS)
        .sort("timestamp", "message_id")
    )

    return retrieval_df


def main():
    input_path = Path(
        "data/processed/whatsapp_messages_with_context.csv"
    )

    output_path = Path(
        "data/processed/retrieval_messages.csv"
    )

    df = pl.read_csv(
        input_path,
        try_parse_dates=True
    )

    retrieval_df = build_retrieval_dataset(df)

    retrieval_df.write_csv(output_path)

    print("Retrieval dataset created!")
    print(f"Output: {output_path}")
    print(f"Eligible messages: {retrieval_df.height}")

    print("\nMessages by context:")
    print(
        retrieval_df.group_by("context_id")
        .agg(pl.len().alias("message_count"))
        .sort("context_id")
    )


if __name__ == "__main__":
    main()
