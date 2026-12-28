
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

    def process_document(self, file_path):
        """Load, classify, extract, register and store a document."""

        documents = self.loader.load(file_path)

        if not documents:
            raise ValueError("No content was extracted from the document.")

        full_text = "\n".join(
            document.page_content for document in documents
        )

        if not full_text.strip():
            raise ValueError("The document contains no readable text.")

        classification = self.classifier.classify(full_text)
        entities = self.ner_agent.extract(full_text)

        self.registry.add_entities(entities)

        self.vector_store.add_documents(documents)

        return {
            "source": file_path,
            "classification": classification,
            "entities": entities,
            "document_count": len(documents),
            "stored": True,
        }
