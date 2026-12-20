import polars as pl

from src.retrieval.context_expander import expand_contexts


def main():
    documents = pl.read_csv(
        "data/processed/message_documents.csv",
        try_parse_dates=True,
    )

    # Expand the context identified in our Q001 evaluation.
    results = expand_contexts(
        documents,
        ["CTX_0004"],
    )

    print("Context expansion results")
    print("=" * 60)

    print("Selected context: CTX_0004")
    print("Messages retrieved:", results.height)

    for row in results.iter_rows(named=True):
        print(f"\n{row['timestamp']} | {row['sender']}")
        print(row["text"])


if __name__ == "__main__":
    main()