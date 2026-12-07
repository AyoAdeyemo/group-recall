
import polars as pl
from pathlib import Path

def build_message_documents(
    df: pl.DataFrame,
) -> pl.DataFrame:
    """
    Convert eligible messages into individual retrieval documents.
    Each document retains references to its original message.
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
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    documents = (
        df.with_columns(
            pl.concat_str(
                [
                    pl.lit("MESSAGE_"),
                    pl.col("message_id").cast(pl.String),
                ]
            ).alias("document_id"),

            pl.col("message").alias("text"),
        )
        .select(
            "document_id",
            "text",
            "message_id",
            "timestamp",
            "sender",
            "context_id",
            "source_line",
            "is_edited",
            "parse_status",
        )
        .sort(["timestamp", "message_id"])
    )

    return documents




def main():
    input_path = Path(
        "data/processed/retrieval_messages.csv"
    )

    output_path = Path(
        "data/processed/message_documents.csv"
    )

    df = pl.read_csv(
        input_path,
        try_parse_dates=True
    )

    documents = build_message_documents(df)

    documents.write_csv(output_path)

    print("Message documents created!")
    print(f"Output: {output_path}")
    print(f"Total documents: {documents.height}")

    print("\nSample documents:")
    print(
        documents.select(
            "document_id",
            "text",
            "context_id"
        ).head(5)
    )


if __name__ == "__main__":
    main()
