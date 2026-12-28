
# Multi-Agent-Research-Assistant

## Role A — NLP and Data Agents

### 1. Overview

Role A is responsible for processing research documents using NLP and data management components.

The main responsibilities include:
- Research Topic Classification
- Named Entity Recognition (NER)
- PDF and TXT Document Loading
- Document Embeddings and Vector Storage
- Entity Registry
- Classification and NER Evaluation

### 2. Research Topics

The Classification Agent supports the following labels:

- SOLAR_ENERGY
- ELECTRIC_VEHICLES
- WATER_POLLUTION
- AI_IN_EDUCATION
- CYBERSECURITY
- OTHER

### 3. Named Entity Recognition

The NER Agent extracts five entity types:

- PERSON
- ORGANIZATION
- LOCATION
- DATE
- TECHNOLOGY

The implementation uses:
- BERT model: `dslim/bert-base-NER`
- Regular Expressions for date extraction
- A predefined dictionary for technology terms

### 4. Document Processing

The DocumentLoader supports:

- PDF files using `pypdf`
- TXT files using Python file handling

Each loaded document is returned as a LangChain `Document` object.

PDF documents are separated by page and include page metadata.

### 5. Vector Database

ChromaDB is used to store and retrieve research documents.

Embedding model:

`sentence-transformers/all-MiniLM-L6-v2`

Main operations:
- Add documents
- Prevent duplicate document insertion
- Similarity search
- Delete collection

### 6. Entity Registry

The Entity Registry stores extracted entities in a JSON file.

Supported operations:
- Add entities
- Prevent duplicate entities
- Retrieve all entities
- Retrieve entities by type
- Search entities
- Save and load registry data

### 7. Research Pipeline

The ResearchPipeline integrates the Role A components.

Processing workflow:

1. Load the research document.
2. Combine document text.
3. Classify the document into a research topic.
4. Extract named entities.
5. Register extracted entities.
6. Store document content in ChromaDB.
7. Return the processing results.

### 8. Evaluation

Classification Evaluation:
- 12 manually labeled examples
- Accuracy: 100%
- Macro Precision: 1.00
- Macro Recall: 1.00
- Macro F1-score: 1.00

NER Evaluation:
- 25 manually labeled sentences
- Precision: 1.00
- Recall: 0.9744
- F1-score: 0.987

**Evaluation Note:** The reported metrics are preliminary development results based on small manually labeled datasets. Some examples were used during component refinement. Therefore, these results should not be considered independent final test results. Larger and separate test datasets are required for reliable final evaluation.

### 9. Testing

Run all project tests using:

```bash
python -m pytest -v
```

Latest test results:

- Total tests: 26
- Passed: 26
- Failed: 0

### 10. Main Project Structure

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

tests/
    test_classification.py
    test_ner.py
    test_entity_registry.py
    test_research_pipeline.py

sample_docs/
    sample.txt
    sample.pdf
```

### 11. Dependencies

Main libraries:

- langchain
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
