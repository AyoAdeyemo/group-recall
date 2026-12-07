
from pathlib import Path
import polars as pl


def main():
    evaluation_path = Path(
        "data/evaluation/retrieval_queries.csv"
    )

    contexts_path = Path(
        "data/processed/context_documents.csv"
    )

    queries = pl.read_csv(evaluation_path)
    contexts = pl.read_csv(contexts_path)

    required_columns = [
        "query_id",
        "question",
        "expected_context_ids",
        "expected_answer",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in queries.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    available_contexts = set(
        contexts["context_id"].to_list()
    )

    print("Evaluation dataset inspection")
    print("-" * 40)

    print(f"Total queries: {queries.height}")

    for row in queries.iter_rows(named=True):
        expected_ids = row["expected_context_ids"].split(";")

        invalid_ids = [
            context_id
            for context_id in expected_ids
            if context_id not in available_contexts
        ]

        print(f"\n{row['query_id']}: {row['question']}")
        print(f"Expected contexts: {expected_ids}")

        if invalid_ids:
            print(f"INVALID CONTEXT IDs: {invalid_ids}")
        else:
            print("Context references: valid")

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
