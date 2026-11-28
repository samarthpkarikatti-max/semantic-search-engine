
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

sentences = [
    "I love learning artificial intelligence.",
    "I enjoy studying AI and machine learning.",
    "The weather is very hot today."
]

embeddings = model.encode(
    sentences,
    normalize_embeddings=True
)

print("Embedding shape:", embeddings.shape)

similarity_1 = np.dot(embeddings[0], embeddings[1])
similarity_2 = np.dot(embeddings[0], embeddings[2])

print("Similar sentences score:", round(float(similarity_1), 4))
print("Unrelated sentences score:", round(float(similarity_2), 4))
