
# Semantic Search Engine

## 1. Project Overview

This project is developed as part of the PromptForge Virtual Internship – Week 2: Embeddings and Semantic Search.

The Semantic Search Engine is a Python-based application that retrieves relevant information based on the meaning and context of user queries rather than relying only on exact keyword matching.

## 2. Features

- Semantic search using text embeddings.
- Keyword-based search for comparison.
- Pretrained Sentence Transformer model.
- Cosine similarity calculation.
- Top 3 relevant search results.
- Interactive command-line interface.
- Local storage of generated embeddings.

## 3. Technologies Used

- Python
- Sentence Transformers
- all-MiniLM-L6-v2
- NumPy
- PyTorch
- JSON

## 4. Project Structure

```text
semantic-search-engine/
│
├── data/
│   └── dataset.json
│
├── embeddings/
│   └── dataset_embeddings.npy
│
├── embed_data.py
├── embedding_basics.py
├── search.py
├── comparison.md
├── reflections.md
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd semantic-search-engine
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## 6. Generate Embeddings

Run:

```bash
python embed_data.py
```

This loads the FAQ dataset and converts the questions and answers into numerical embeddings using the all-MiniLM-L6-v2 model.

The generated embeddings are saved in:

```text
embeddings/dataset_embeddings.npy
```

## 7. Run the Embedding Experiment

```bash
python embedding_basics.py
```

This demonstrates sentence embeddings and cosine similarity.

## 8. Run the Search Engine

```bash
python search.py
```

Available options:

1. Semantic Search
2. Keyword Search
3. Compare Both

Enter a query to retrieve the top 3 relevant results.

Type `exit` to quit.

## 9. Dataset

The project uses a JSON dataset containing 30 frequently asked questions and answers related to Python, Artificial Intelligence, Machine Learning and Semantic Search.

## 10. Learning Outcomes

- Understanding text embeddings.
- Learning semantic similarity.
- Implementing cosine similarity.
- Building a semantic search application.
- Comparing keyword search and semantic search.
- Understanding vector databases.

## 11. Conclusion

This project demonstrates how text embeddings and cosine similarity can be used to develop a semantic search engine that retrieves information based on meaning and context.

## 12. Internship

PromptForge Virtual Internship  
Week 2: Embeddings and Semantic Search  
Powered by CodGen.
