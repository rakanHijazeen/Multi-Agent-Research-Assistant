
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
- Integration with the Shared State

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

The OTHER label is returned when the highest similarity score is below the classification threshold (0.10).

The confidence score represents cosine similarity, not a calibrated probability.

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

Adjacent entity fragments of the same type are merged to improve entity extraction and avoid fragmented WordPiece outputs.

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

## 11. Shared State Integration

Role A integrates its pipeline outputs with the shared state used by the other project roles.

The shared state is defined in:

- `orchestration/state.py`
- `orchestration/adapter.py`

The adapter provides conversion functions to map Role A outputs into the shared data structures.

The integration includes:

- Research topic classification
- Extracted entities
- Retrieved documents
- Document classification
- Relevance labels
- Citation metadata

The pipeline was tested with the shared state version provided by Role B.

Compatibility checks confirmed that the pipeline outputs match the expected shared state fields and structures.

Any future changes to the shared state should be checked against the adapter and pipeline.

## 12. Evaluation

### 12.1 Topic Classification — Knowledge Base Evaluation

The evaluation uses 15 research papers from the curated knowledge base, with their topic labels obtained from their corresponding knowledge base folders.

Results:

- Total evaluated papers: 15
- Accuracy: 100%
- Precision: 1.00 for each represented topic
- Recall: 1.00 for each represented topic
- F1-score: 1.00 for each represented topic

Note: This is an initial in-knowledge-base evaluation. The papers are not an independent external test set. The OTHER class had no examples in this evaluation, so its performance was not measured.

### 12.2 External Topic Classification Evaluation

An additional evaluation was conducted using 15 examples from topics outside the five supported research categories.

Results:

- Total examples: 15
- Correct OTHER predictions: 13
- OTHER recall: 86.67%

Two examples were incorrectly classified:

- Cooking was classified as WATER_POLLUTION.
- Astronomy was classified as AI_IN_EDUCATION.

### 12.3 External Research Paper Evaluation

Two real research papers outside the Knowledge Base were used to evaluate classification on external documents:

- Healthcare and Medicine
- Psychology

Both papers were expected to be classified as OTHER.

Results:

| Paper | Expected | Predicted |
|---|---|---|
| Healthcare | OTHER | CYBERSECURITY |
| Psychology | OTHER | CYBERSECURITY |

Results:

- Total papers: 2
- Correct OTHER predictions: 0
- OTHER recall: 0%

This evaluation revealed a limitation in the current TF-IDF topic classification approach. The classifier assigned both external papers to CYBERSECURITY because their similarity scores exceeded the current threshold.

The results are retained as evidence of the classifier's current limitations. Further validation and improvement of the classification method are needed.

### 12.4 Relevance Classification Evaluation

The relevance evaluation uses 25 manually prepared query-document examples:

- Relevant examples: 20
- Irrelevant examples: 5

Results:

- Accuracy: 88%
- Macro Precision: 0.81
- Macro Recall: 0.93
- Macro F1-score: 0.84
- Weighted F1-score: 0.89

The relevance threshold is -10.0.

The evaluation produced three false-negative predictions, where relevant examples were classified as irrelevant.

### 12.5 Named Entity Recognition Evaluation — Synthetic Examples

The initial NER evaluation uses 25 manually labeled test sentences.

Results:

- True Positives: 38
- False Positives: 0
- False Negatives: 1
- Micro Precision: 1.00
- Micro Recall: 0.9744
- Micro F1-score: 0.987

The evaluation includes five entity types:

PERSON, ORGANIZATION, LOCATION, DATE, and TECHNOLOGY.

### 12.6 Named Entity Recognition Evaluation — Real Research Paper

An additional NER evaluation was performed using seven manually annotated excerpts from a real research paper about Artificial Intelligence in Education.

Results:

- Evaluated excerpts: 7
- True Positives: 26
- False Positives: 0
- False Negatives: 0
- Micro Precision: 1.00
- Micro Recall: 1.00
- Micro F1-score: 1.00

All evaluated entity types achieved a score of 1.00 for precision, recall, and F1-score.

Note: This is a small evaluation sample from one research paper and should not be interpreted as a general NER performance benchmark.

### 12.7 Evaluation Note

The reported metrics are preliminary results based on small evaluation datasets.

The topic classification evaluation uses the 15 curated knowledge base papers and their folder labels. External classification was tested using 15 out-of-scope examples and two real research papers.

The NER evaluation uses both manually prepared sentences and manually annotated excerpts from one real research paper. Relevance evaluation uses manually prepared query-document examples.

These results should not be considered evidence of generalization to all research documents. Larger and independent test datasets are required for reliable final evaluation.

## 13. Testing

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

## 14. Main Project Structure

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

orchestration/
    __init__.py
    adapter.py
    state.py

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
    classification_external_evaluation.py
    classification_external_papers.py
    ner_evaluation.py
    evaluate_ner_real_paper.py
    relevance_evaluation.py
    relevance_holdout_data.py
    cross_encoder_holdout_test.py
    cross_encoder_threshold_analysis.py
    cross_encoder_relevance_test.py
    external_documents/
        healthcare_paper.pdf
        psychology_paper.pdf
    results/
        classification_predictions.csv
        classification_report.txt
        classification_external_predictions.csv
        classification_external_report.txt
        classification_external_papers.csv
        classification_external_papers_report.txt
        ner_report.txt
        ner_real_paper_report.txt
        ner_real_paper_results.json
        relevance_report.txt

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

Note: External research PDFs, local ChromaDB data, and the generated entity registry are kept locally and are not included in Git.

## 15. Dependencies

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
