
import polars as pl

from src.retrieval.embedder import (
    load_embedding_model,
    generate_embeddings,
)
from src.retrieval.semantic_search import rank_documents


def main():
    # Load message documents
    documents = pl.read_csv(
        "data/processed/message_documents.csv",
        try_parse_dates=True,
    )

    print(f"Loaded {documents.height} message documents.")

    # Load embedding model
    model = load_embedding_model()

    # Generate embeddings for all messages
    document_texts = documents["text"].to_list()

    print("\nGenerating document embeddings...")

    document_embeddings = generate_embeddings(
        document_texts,
        model,
    )

    # Test question
    question = "Where is the latest dataset stored?"

    print(f"\nQuestion: {question}")

    # Generate question embedding
    query_embedding = generate_embeddings(
        [question],
        model,
    )

    # Rank documents
    results = rank_documents(
        query_embedding[0],
        document_embeddings,
        documents,
        top_k=5,
    )

    # Display results
    print("\nTop 5 search results")
    print("=" * 80)

    for row in results.iter_rows(named=True):
        print(f"\nDocument: {row['document_id']}")
        print(f"Similarity: {row['similarity_score']:.4f}")
        print(f"Sender: {row['sender']}")
        print(f"Context: {row['context_id']}")
        print(f"Message: {row['text']}")


if __name__ == "__main__":
    main()
