
import polars as pl

from src.retrieval.embedder import (
    load_embedding_model,
    generate_embeddings,
)
from src.retrieval.semantic_search import rank_documents


DOCUMENTS_PATH = "data/processed/message_documents.csv"
QUERIES_PATH = "data/evaluation/retrieval_queries.csv"

TOP_K = 5


def main():
    # 1. Load message documents and evaluation questions
    documents = pl.read_csv(
        DOCUMENTS_PATH,
        try_parse_dates=True,
    )

    queries = pl.read_csv(QUERIES_PATH)

    print(f"Loaded {documents.height} message documents.")
    print(f"Loaded {queries.height} evaluation questions.")

    # 2. Load the embedding model
    model = load_embedding_model()

    # 3. Generate document embeddings once
    document_texts = documents["text"].to_list()

    print("\nGenerating document embeddings...")

    document_embeddings = generate_embeddings(
        document_texts,
        model,
    )

    # 4. Generate embeddings for all evaluation questions
    questions = queries["question"].to_list()

    print("\nGenerating question embeddings...")

    query_embeddings = generate_embeddings(
        questions,
        model,
    )

    # 5. Evaluate each question
    hit_at_5 = []
    recall_at_5 = []
    reciprocal_ranks = []

    print("\nBASELINE EVALUATION")
    print("=" * 80)

    for index, query in enumerate(
        queries.iter_rows(named=True)
    ):
        question = query["question"]

        expected_contexts = {
                context_id.strip()
                for context_id in query["expected_context_ids"].split(";")
                if context_id.strip()
            }

        # Rank all messages for this question
        message_results = rank_documents(
            query_embeddings[index],
            document_embeddings,
            documents,
            top_k=documents.height,
        )

        # Aggregate message scores by context.
        # Each context receives its highest message similarity score.
        context_results = (
            message_results
            .group_by("context_id")
            .agg(
                pl.col("similarity_score")
                .max()
                .alias("context_score")
            )
            .sort("context_score", descending=True)
        )

        ranked_contexts = context_results["context_id"].to_list()

        top_contexts = ranked_contexts[:TOP_K]

        # Calculate context retrieval metrics
        retrieved_relevant = (
            set(top_contexts) & expected_contexts
        )

        hit = int(bool(retrieved_relevant))

        recall = (
            len(retrieved_relevant) / len(expected_contexts)
            if expected_contexts
            else 0.0
        )

        first_relevant_rank = next(
            (
                rank
                for rank, context_id in enumerate(
                    ranked_contexts, start=1
                )
                if context_id in expected_contexts
            ),
            None,
        )

        reciprocal_rank = (
            1 / first_relevant_rank
            if first_relevant_rank is not None
            else 0.0
        )

        hit_at_5.append(hit)
        recall_at_5.append(recall)
        reciprocal_ranks.append(reciprocal_rank)

        # Display results
        print(f"\n{query['query_id']}: {question}")
        print("-" * 80)

        print("Expected contexts:", sorted(expected_contexts))
        print("Top retrieved contexts:", top_contexts)

        print("Relevant contexts found:", sorted(retrieved_relevant))
        print(f"Hit@5: {hit}")
        print(f"Recall@5: {recall:.2f}")
        print("First relevant context rank:", first_relevant_rank)

    # 6. Display overall evaluation
    print("\n\nOVERALL BASELINE METRICS")
    print("=" * 80)

    print(f"Hit@5: {sum(hit_at_5) / len(hit_at_5):.3f}")
    print(f"Recall@5: {sum(recall_at_5) / len(recall_at_5):.3f}")
    print(f"Mean Reciprocal Rank: {sum(reciprocal_ranks) / len(reciprocal_ranks):.3f}")


if __name__ == "__main__":
    main()
