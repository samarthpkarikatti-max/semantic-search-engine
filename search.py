
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "dataset.json"
EMBEDDING_FILE = BASE_DIR / "embeddings" / "dataset_embeddings.npy"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 3

print("Loading dataset...")
with open(DATA_FILE, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("Loading cached embeddings...")
dataset_embeddings = np.load(EMBEDDING_FILE)

if len(dataset) != len(dataset_embeddings):
    raise ValueError("Dataset and embedding counts do not match.")

print("Loading model...")
model = SentenceTransformer(MODEL_NAME)


def semantic_search(query, top_k=TOP_K):
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    # Cosine similarity using normalized vectors
    scores = np.dot(dataset_embeddings, query_vector)

    top_indices = np.argsort(scores)[::-1][:top_k]

    return [
        (dataset[i], float(scores[i]))
        for i in top_indices
    ]


def keyword_search(query, top_k=TOP_K):
    words = set(query.lower().split())
    results = []

    for item in dataset:
        text = (
            item["question"] + " " + item["answer"]
        ).lower()

        matches = sum(
            1 for word in words if word in text
        )

        if matches > 0:
            results.append((item, matches))

    results.sort(key=lambda x: x[1], reverse=True)

    return results[:top_k]


def display_results(title, results):
    print(f"\n===== {title} =====")

    if not results:
        print("No matching results found.")
        return

    for rank, (item, score) in enumerate(results, 1):
        print(f"\nResult {rank}")
        print("Question:", item["question"])
        print("Answer:", item["answer"])
        print("Score:", round(score, 4))


def main():
    print("\n================================")
    print("      SEMANTIC SEARCH ENGINE")
    print("================================")

    print("1. Semantic Search")
    print("2. Keyword Search")
    print("3. Compare Both")
    print("Type exit to quit.")

    while True:
        choice = input("\nChoose option (1/2/3): ").strip()

        if choice.lower() == "exit":
            print("Thank you for using Semantic Search!")
            break

        if choice not in ["1", "2", "3"]:
            print("Invalid option. Choose 1, 2 or 3.")
            continue

        query = input("Enter your search query: ").strip()

        if not query:
            print("Please enter a valid query.")
            continue

        if choice in ["1", "3"]:
            semantic_results = semantic_search(query)
            display_results(
                "SEMANTIC SEARCH RESULTS",
                semantic_results
            )

        if choice in ["2", "3"]:
            keyword_results = keyword_search(query)
            display_results(
                "KEYWORD SEARCH RESULTS",
                keyword_results
            )


if __name__ == "__main__":
    main()
