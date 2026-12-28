
"""Integration pipeline for Role A research agents."""

from agents.classification.classifier import ClassificationAgent
from agents.ner.ner_agent import NERAgent
from agents.document_processing.loaders import DocumentLoader
from agents.entity_registry.registry import EntityRegistry
from vector_store.chroma_store import ResearchVectorStore


class ResearchPipeline:
    """Processes research documents using Role A components."""

    def __init__(self):
        self.loader = DocumentLoader()
        self.classifier = ClassificationAgent()
        self.ner_agent = NERAgent()
        self.registry = EntityRegistry()
        self.vector_store = ResearchVectorStore()

    def process_document(
        self,
        file_path,
        research_query=None,
        retrieval_k=3,
    ):
        """Load, classify, extract, register, store and retrieve documents."""

        # 1. Load the document.
        documents = self.loader.load(file_path)

        if not documents:
            raise ValueError("No content was extracted from the document.")

        full_text = "\n".join(
            document.page_content for document in documents
        )

        if not full_text.strip():
            raise ValueError("The document contains no readable text.")

        # 2. Classify the document topic.
        classification = self.classifier.classify(full_text)

        # 3. Extract named entities.
        entities = self.ner_agent.extract(full_text)

        # 4. Register extracted entities.
        self.registry.add_entities(entities)

        # 5. Store documents in ChromaDB.
        storage_result = self.vector_store.add_documents(documents)

        # 6. Retrieve relevant documents and evaluate relevance.
        retrieved_documents = []

        if research_query is not None:
            if not isinstance(research_query, str) or not research_query.strip():
                raise ValueError(
                    "Research query must be a non-empty string."
                )

            retrieved = self.vector_store.search(
                research_query,
                k=retrieval_k,
            )

            for document in retrieved:
                relevance = self.classifier.classify_relevance(
                    research_query,
                    document.page_content,
                )

                retrieved_documents.append({
                    "source": document.metadata.get("source", "unknown"),
                    "content": document.page_content,
                    "relevance": relevance,
                })

        return {
            "source": file_path,
            "classification": classification,
            "entities": entities,
            "document_count": len(documents),
            "stored": True,
            "storage": storage_result,
            "retrieved_documents": retrieved_documents,
        }
