# Multi-Agent-Research-Assistant

## Role A — NLP and Data Agents

### 1. Overview

Role A is responsible for processing research documents using NLP and data management components.

The main responsibilities include:
- Research Topic Classification
- Relevance Classification
- Named Entity Recognition (NER)
- PDF and TXT Document Loading
- Document Embeddings and Vector Storage
- Entity Registry
- Classification and NER Evaluation

### 2. Research Topic Classification

The Classification Agent classifies research documents into the following topics:

- SOLAR_ENERGY
- ELECTRIC_VEHICLES
- WATER_POLLUTION
- AI_IN_EDUCATION
- CYBERSECURITY
- OTHER

The topic classification uses TF-IDF features and cosine similarity to compare document text with predefined topic descriptions.

### 3. Relevance Classification

The Classification Agent also checks whether a document is relevant or irrelevant to a given research query.

The implementation uses the Cross-Encoder model:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

The model compares the research query with the document text and returns a relevance label.

### 4. Named Entity Recognition

The NER Agent extracts five entity types:

- PERSON
- ORGANIZATION
- LOCATION
- DATE
- TECHNOLOGY

The implementation uses:
- BERT model: `dslim/bert-base-NER` for person, organization, and location extraction.
- Regular Expressions for date extraction.
- A predefined dictionary for technology term extraction.

### 5. Document Processing

The DocumentLoader supports:

- PDF files using LangChain `PyPDFLoader`.
- TXT files using LangChain `TextLoader`.

Each loaded document is returned as a LangChain `Document` object.

PDF documents are separated by page and include page metadata.

### 6. Vector Database

ChromaDB is used to store and retrieve research documents.

Embedding model:

`sentence-transformers/all-MiniLM-L6-v2`

Main operations:
- Add documents
- Prevent duplicate document insertion
- Similarity search
- Delete collection

The vector store uses LangChain integration with ChromaDB.

### 7. Entity Registry

The Entity Registry stores extracted entities in a JSON file.

Supported operations:
- Add entities
- Prevent duplicate entities
- Retrieve all entities
- Retrieve entities by type
- Search entities
- Save and load registry data

### 8. Research Pipeline

The ResearchPipeline integrates the Role A components.

Processing workflow:

1. Load the research document.
2. Combine document text.
3. Classify the document into a research topic.
4. Extract named entities.
5. Register extracted entities.
6. Store document content in ChromaDB.
7. Optionally retrieve similar documents based on a research query.
8. Classify retrieved documents as relevant or irrelevant.
9. Return the processing results.

### 9. Evaluation

**Topic Classification Evaluation:**
- 12 manually labeled examples.
- Accuracy: 100%.
- Macro Precision: 1.00.
- Macro Recall: 1.00.
- Macro F1-score: 1.00.

**Relevance Classification Evaluation:**
- 25 manually prepared holdout examples.
- Accuracy: 88%.
- Macro Precision: 0.88.
- Macro Recall: 0.90.
- Macro F1-score: 0.88.

**NER Evaluation:**
- 25 manually labeled sentences.
- Micro Precision: 1.00.
- Micro Recall: 0.9744.
- Micro F1-score: 0.987.

**Evaluation Note:** The reported metrics are preliminary results based on small manually prepared datasets. These results should not be considered evidence of generalization to larger or independent datasets. Larger and separate test datasets are required for reliable final evaluation.

### 10. Testing

Run all project tests using:

```bash
python -m pytest -v
```

Latest test results:

- Total tests: 36
- Passed: 36
- Failed: 0

### 11. Main Project Structure

```text
agents/
    classification/
        classifier.py
        labels.py
    ner/
        ner_agent.py
    document_processing/
        loaders.py
        research_pipeline.py
    entity_registry/
        registry.py

vector_store/
    chroma_store.py

evaluation/
    classification_evaluation.py
    ner_evaluation.py
    relevance_evaluation.py
    relevance_holdout_data.py
    cross_encoder_holdout_test.py

tests/
    test_classification.py
    test_ner.py
    test_entity_registry.py
    test_research_pipeline.py
    test_vector_store.py

sample_docs/
    sample.txt
    sample.pdf
```

### 12. Dependencies

Main libraries:

- langchain
- langchain-community
- langchain-core
- langchain-chroma
- langchain-huggingface
- chromadb
- transformers
- sentence-transformers
- scikit-learn
- pandas
- numpy
- pypdf
- pytest

Install dependencies using:

```bash
pip install -r requirements.txt
```