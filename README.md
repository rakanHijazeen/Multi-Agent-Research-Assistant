
# Multi-Agent Research Assistant

# Role A — NLP and Data Agents

## 1. Overview

Role A is responsible for processing research documents using NLP, document processing, and data management components.

The main responsibilities include:

- Research Topic Classification
- Relevance Classification
- Named Entity Recognition (NER)
- PDF and TXT Document Loading
- Document Chunking
- Document Embeddings and Vector Storage
- Research Knowledge Base Management
- Entity Registry
- Classification and NER Evaluation

## 2. Research Topic Classification

The Classification Agent classifies research documents into the following topics:

- SOLAR_ENERGY
- ELECTRIC_VEHICLES
- WATER_POLLUTION
- AI_IN_EDUCATION
- CYBERSECURITY
- OTHER

The topic classification uses TF-IDF features and cosine similarity to compare document text with predefined topic descriptions.

The agent returns:
- Predicted topic label
- Confidence score based on cosine similarity
- Similarity scores for the available topics

The OTHER label is returned when the highest similarity score is below the classification threshold.

## 3. Relevance Classification

The Classification Agent also checks whether a document is relevant or irrelevant to a given research query.

The implementation uses the pretrained Cross-Encoder model:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

The model compares the research query with the document text and returns a binary relevance label:

- relevant
- irrelevant

The current relevance threshold is -10.0.

The Cross-Encoder score is a model ranking score, not a probability.

## 4. Named Entity Recognition

The NER Agent extracts five entity types:

- PERSON
- ORGANIZATION
- LOCATION
- DATE
- TECHNOLOGY

The implementation uses a hybrid approach:

- BERT model: `dslim/bert-base-NER` for person, organization, and location extraction.
- Regular Expressions for date extraction.
- A predefined dictionary for technology term extraction.

Each extracted entity includes:

- Entity text
- Entity type
- Start and end offsets
- Confidence score when available
- Extraction method

## 5. Document Processing and Chunking

The DocumentLoader supports:

- PDF files using LangChain `PyPDFLoader`.
- TXT files using LangChain `TextLoader`.

Each loaded document is returned as a LangChain `Document` object.

The document processing pipeline uses recursive character text splitting to divide documents into smaller chunks before storing them in ChromaDB.

Chunking configuration:

- Chunk size: 1000 characters
- Chunk overlap: 200 characters

Each chunk includes metadata such as:

- Document ID
- Chunk ID
- Chunk index
- Start and end character positions
- Source file
- File type
- PDF page number when available

Stable chunk IDs are generated to support document tracking and prevent duplicate insertion.

## 6. Research Knowledge Base

A curated research knowledge base is included in the project.

It contains 15 research papers distributed across five research topics:

| Topic | Number of Papers |
|---|---:|
| SOLAR_ENERGY | 3 |
| ELECTRIC_VEHICLES | 3 |
| WATER_POLLUTION | 3 |
| AI_IN_EDUCATION | 3 |
| CYBERSECURITY | 3 |
| Total | 15 |

The `knowledge_base/metadata.json` file stores research paper information, including:

- Title
- Authors
- Publication year
- DOI
- URL
- Topic
- Language

The ResearchPipeline processes the knowledge base by loading documents, classifying topics, splitting documents into chunks, extracting entities, and storing chunks in ChromaDB.

## 7. Document Metadata and Citations

Document metadata is used to support document tracking, retrieval, and citation generation.

The metadata includes:

- Document and chunk IDs
- Chunk index and character offsets
- Source and file type
- PDF page number when available
- Title and authors
- DOI and URL
- Publication year and publication date when available
- Topic and language
- Processing timestamp
- Citation fields
- Retrieval rank and retrieval score when available

The pipeline builds citation information from available document metadata.

Some optional fields, such as section, tenant ID, and project ID, are currently reserved and may remain empty when the information is unavailable.

## 8. Vector Database

ChromaDB is used to store and retrieve research document chunks.

Embedding model:

`sentence-transformers/all-MiniLM-L6-v2`

The vector store uses LangChain integration with ChromaDB.

Main operations:

- Add document chunks
- Prevent duplicate chunk insertion
- Similarity search
- Retrieve relevant document chunks
- Delete collection

The ChromaDB collection is persisted locally and is populated through the research document ingestion pipeline.

Retrieved documents include retrieval information such as ranking and similarity distance.

## 9. Entity Registry

The Entity Registry stores extracted entities in a JSON file.

Each entity contains information such as:

- Entity text
- Entity type
- Normalized text
- Canonical ID
- Document ID
- Chunk ID
- Chunk index
- Source location
- Page number when available
- Start and end offsets
- Confidence score
- Extraction method

Supported operations:

- Add entities
- Prevent duplicate entities
- Track entity occurrences
- Retrieve entities by type
- Search entities
- Save and load registry data

The registry supports tracing entities back to their source documents and chunks.

The generated registry file is stored locally and excluded from Git.

## 10. Research Pipeline

The ResearchPipeline integrates the Role A components.

Processing workflow:

1. Load the research document.
2. Combine document text.
3. Generate a document ID.
4. Classify the document into a research topic.
5. Split the document into overlapping chunks.
6. Extract named entities from each chunk.
7. Register extracted entities with document and chunk information.
8. Generate document embeddings.
9. Store chunks in ChromaDB.
10. Optionally retrieve similar chunks based on a research query.
11. Classify retrieved documents as relevant or irrelevant.
12. Generate citation metadata for retrieved documents.
13. Return the processing results.

The pipeline also supports processing all documents in the curated knowledge base.

## 11. Evaluation

### Topic Classification Evaluation

The evaluation uses 15 research papers from the curated knowledge base, with their topic labels obtained from their corresponding knowledge base folders.

Results:

- Total evaluated papers: 15
- Accuracy: 100%
- Precision: 1.00 for each evaluated topic
- Recall: 1.00 for each evaluated topic
- F1-score: 1.00 for each evaluated topic

Note: This is an initial in-knowledge-base evaluation. The papers are not an independent external test set, and further evaluation on unseen documents is required.

### Relevance Classification Evaluation

The holdout evaluation uses 25 manually prepared examples.

Results:

- Accuracy: 88%
- Macro Precision: 0.88
- Macro Recall: 0.90
- Macro F1-score: 0.88

The relevance threshold is -10.0.

### Named Entity Recognition Evaluation

The NER evaluation uses 25 manually labeled sentences.

Results:

- True Positives: 38
- False Positives: 0
- False Negatives: 1
- Micro Precision: 1.00
- Micro Recall: 0.9744
- Micro F1-score: 0.987

The evaluation includes five entity types: PERSON, ORGANIZATION, LOCATION, DATE, and TECHNOLOGY.

### Evaluation Note

The reported metrics are preliminary results based on small evaluation datasets.

The topic classification evaluation uses the 15 curated knowledge base papers and their folder labels. The NER evaluation uses manually prepared sentences, while relevance evaluation uses manually prepared query-document examples.

These results should not be considered evidence of generalization to all research documents. Larger and independent test datasets are required for reliable final evaluation.

## 12. Testing

Run all project tests using:

```bash
python -m pytest -v
```

Latest test results:

- Total tests: 45
- Passed: 45
- Failed: 0

All tests passed successfully.

The test suite covers:

- Document chunking
- Chunk overlap and ID generation
- Topic and relevance classification
- Entity extraction
- Entity registry operations
- Research pipeline processing
- Knowledge base processing
- ChromaDB storage and retrieval

## 13. Main Project Structure

```text
agents/
    classification/
        classifier.py
        labels.py
    ner/
        ner_agent.py
    document_processing/
        loaders.py
        chunker.py
        research_pipeline.py
    entity_registry/
        registry.py

vector_store/
    chroma_store.py

knowledge_base/
    metadata.json
    solar_energy/
    electric_vehicles/
    water_pollution/
    ai_in_education/
    cybersecurity/

evaluation/
    classification_evaluation.py
    ner_evaluation.py
    relevance_evaluation.py
    relevance_holdout_data.py
    cross_encoder_holdout_test.py
    cross_encoder_threshold_analysis.py
    cross_encoder_relevance_test.py
    results/

tests/
    test_chunker.py
    test_classification.py
    test_ner.py
    test_entity_registry.py
    test_research_pipeline.py
    test_vector_store.py

sample_docs/
    sample.txt
    sample.pdf
```

## 14. Dependencies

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
