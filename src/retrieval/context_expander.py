import polars as pl


def expand_contexts(
    documents: pl.DataFrame,
    context_ids: list[str],
) -> pl.DataFrame:
    """
    Retrieve all messages belonging to the selected contexts.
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
        column
        for column in required_columns
        if column not in documents.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if not context_ids:
        return documents.head(0)

    expanded_documents = (
        documents
        .filter(
            pl.col("context_id").is_in(context_ids)
        )
        .sort(["timestamp", "message_id"])
    )

    return expanded_documents