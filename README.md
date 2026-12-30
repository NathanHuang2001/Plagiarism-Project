# Plagiarism Detection Project

A Python prototype for detecting potentially plagiarized scientific abstracts using BERT embeddings, cosine similarity, and multilingual machine translation.

This project is adapted from Pinecone's plagiarism-detection example so that it can run on Unix-based systems.

## How It Works

1. `Preprocessing.py` loads `document/source_data.csv`, removes rows without abstracts, and selects five source articles.
2. `BERT_model.py` converts each article into a BERT embedding.
3. `vector_database.py` stores those embeddings alongside their abstracts and paper IDs.
4. `machine_translation.py` translates supported non-English text into English.
5. `plagarism_analysis.py` generates an embedding for incoming text and compares it with the source embeddings using cosine similarity.
6. `run.py` demonstrates the analysis with an article selected from the source data and a separate French abstract.

## Requirements

- Python 3
- Internet access for downloading Hugging Face models
- A sufficiently large memory allocation for TensorFlow and PyTorch

Install the required Python packages:

```bash
pip install pandas torch numpy keras transformers langdetect sentencepiece scikit-learn tensorflow tqdm
```

## Usage

From the project root, run:

```bash
python run.py
```

The script prints a dictionary for each submitted article. It includes:

- `article_submitted`
- `most_similar_article`
- `similarity_score`
- `is_plagiarism`

The default similarity threshold is `0.2` in `run.py`. Lowering or raising the threshold changes how strictly the result is classified as plagiarism.

To analyze different text, update `english_article_to_check` or pass an existing abstract to `run_plagiarism_analysis()`:

```python
from plagarism_analysis import run_plagiarism_analysis
from vector_database import vector_database

result = run_plagiarism_analysis(
    "Text to compare",
    vector_database,
    plagiarism_threshold=0.2,
)
print(result)
```

## Data

- `document/source_data.csv` contains the source abstracts and paper IDs used to build the vector database.
- `document/test_data.csv` contains test data.

The source set currently contains a small number of sample records, and five records are selected randomly at startup.

## Supported Languages

The project detects and translates German (`de`), French (`fr`), Greek (`el`), Japanese (`ja`), and Russian (`ru`) text into English. English is used directly.

Unsupported languages stop the analysis with an error.

## Project Files

| File | Purpose |
| --- | --- |
| `run.py` | Example entry point |
| `Preprocessing.py` | Loads and samples source abstracts |
| `BERT_model.py` | Loads BERT and creates text embeddings |
| `vector_database.py` | Builds the in-memory embedding database |
| `machine_translation.py` | Downloads and runs language-specific translation models |
| `plagarism_analysis.py` | Detects language and computes cosine similarity |

## Reference

The original implementation was based on the [Pinecone plagiarism detection article](https://www.pinecone.io/learn/plagiarism-detection/).
