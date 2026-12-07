import json
import polars as pl
from pathlib import Path


def build_context_documents(
    df: pl.DataFrame,
) -> pl.DataFrame:
    """
    Combine messages belonging to the same chronological context
    into a single retrieval document.
    """

    required_columns = [
        "document_id",
        "text",
        "message_id",
        "timestamp",
        "sender",
        "context_id",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    ordered_df = df.sort(
        ["timestamp", "message_id"]
    )

    context_documents = (
        ordered_df
        .with_columns(
            pl.when(pl.col("sender").is_not_null())
            .then(pl.col("sender"))
            .otherwise(pl.lit("Unknown sender"))
            .alias("display_sender"),

            pl.col("timestamp")
            .dt.strftime("%Y-%m-%d %H:%M")
            .alias("formatted_timestamp"),
        )
        .with_columns(
            pl.concat_str(
                [
                    pl.col("formatted_timestamp"),
                    pl.lit(" | "),
                    pl.col("display_sender"),
                    pl.lit(": "),
                    pl.col("text"),
                ]
            ).alias("formatted_message")
        )
        .group_by("context_id", maintain_order=True)
        .agg(
            pl.col("formatted_message")
            .str.join("\n")
            .alias("text"),

            pl.col("message_id")
            .alias("message_ids"),

            pl.col("document_id")
            .alias("source_document_ids"),

            pl.col("timestamp")
            .min()
            .alias("start_timestamp"),

            pl.col("timestamp")
            .max()
            .alias("end_timestamp"),

            pl.len()
            .alias("message_count"),
        )
        .with_columns(
            pl.concat_str(
                [
                    pl.lit("CONTEXT_"),
                    pl.col("context_id"),
                ]
            ).alias("document_id")
        )
        .select(
            "document_id",
            "context_id",
            "text",
            "message_ids",
            "source_document_ids",
            "start_timestamp",
            "end_timestamp",
            "message_count",
        )
        .sort("start_timestamp")
    )

    return context_documents





def main():
    input_path = Path(
        "data/processed/message_documents.csv"
    )

    output_path = Path(
        "data/processed/context_documents.csv"
    )

    df = pl.read_csv(
        input_path,
        try_parse_dates=True
    )

    documents = build_context_documents(df)

    csv_documents = documents.with_columns(
    pl.col("message_ids").map_elements(
        lambda values: json.dumps(values.to_list()),
        return_dtype=pl.String
    ),
    pl.col("source_document_ids").map_elements(
        lambda values: json.dumps(values.to_list()),
        return_dtype=pl.String
    ),
    )

    csv_documents.write_csv(output_path)

    print("Context documents created!")
    print(f"Output: {output_path}")
    print(f"Total context documents: {documents.height}")

    print("\nContext distribution:")
    print(
        documents.select(
            "document_id",
            "message_count",
            "start_timestamp",
            "end_timestamp",
        )
    )

    print("\nSample context document:")
    print(documents.select("text").head(1).item())


if __name__ == "__main__":
    main()
