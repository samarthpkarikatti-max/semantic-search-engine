
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "dataset.json"
OUTPUT_DIR = BASE_DIR / "embeddings"
OUTPUT_FILE = OUTPUT_DIR / "dataset_embeddings.npy"

# Pretrained embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    print("\n===== SEMANTIC SEARCH: EMBEDDING GENERATION =====")

    # Check dataset
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    # Load dataset
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Dataset must be a non-empty JSON list.")

    # Combine question and answer
    texts = [
        f"Question: {item['question']} Answer: {item['answer']}"
        for item in dataset
    ]

    print(f"\nLoaded {len(texts)} FAQ entries.")

    # Load embedding model
    print("\nLoading pretrained model...")
    model = SentenceTransformer(MODEL_NAME)

    # Generate embeddings
    print("\nGenerating embeddings...")
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save embeddings
    np.save(OUTPUT_FILE, embeddings)

    print("\n===== GENERATION COMPLETED =====")
    print(f"Number of entries: {len(texts)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Saved location: {OUTPUT_FILE}")
    print("\nAll embeddings generated successfully!")


if __name__ == "__main__":
    main()
