
# Week 2 – Learning Reflections
## Embeddings and Semantic Search

### 1. What are embeddings and how do they represent text?

Embeddings are numerical representations of text in the form of vectors. They convert sentences and words into numerical values that capture their semantic meaning.

In this project, I used the Sentence Transformer model all-MiniLM-L6-v2 to convert 30 FAQ questions and answers into 384-dimensional vectors.

These vectors help the system identify relationships between sentences based on their meaning rather than only matching exact words.

### 2. Give an example where semantic search beats keyword search.

Consider the query:

"How can computers understand human language?"

A keyword search looks for matching words in the dataset. It may fail to identify relevant information if the exact words are not present.

Semantic search understands the meaning of the query and can retrieve related information about Natural Language Processing (NLP).

Therefore, semantic search is more useful when users express the same idea using different words.

### 3. What are the limitations of in-memory search? How does ChromaDB help?

In-memory search stores embeddings in the computer's memory or local files. It can become inefficient when the dataset grows very large.

Some limitations include:
- High memory usage for large datasets.
- Slower retrieval when searching through many vectors.
- Limited scalability.
- Additional work required for persistent storage and indexing.

ChromaDB is a vector database that helps store, manage and retrieve embeddings efficiently. It provides similarity search and persistent storage, making it useful for larger semantic search applications.

### 4. Key Learning Outcomes

- Learned how text embeddings represent semantic meaning.
- Understood how Sentence Transformers generate vectors.
- Implemented cosine similarity for comparing text embeddings.
- Developed a semantic search engine using Python.
- Compared keyword search with semantic search.
- Understood the role of vector databases such as ChromaDB.

### 5. Conclusion

This assignment helped me understand how semantic search works using text embeddings and vector similarity. I successfully developed a Python-based search engine that retrieves relevant information based on the meaning of user queries.
