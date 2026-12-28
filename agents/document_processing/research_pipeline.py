
"""Integration pipeline for Role A research agents."""

import hashlib
from pathlib import Path

from agents.classification.classifier import ClassificationAgent
from agents.ner.ner_agent import NERAgent
from agents.document_processing.loaders import DocumentLoader
from agents.document_processing.chunker import DocumentChunker
from agents.entity_registry.registry import EntityRegistry
from vector_store.chroma_store import ResearchVectorStore


class ResearchPipeline:
    """Processes research documents using Role A components."""

    def __init__(self):
        self.loader = DocumentLoader()
        self.chunker = DocumentChunker(
            chunk_size=1000,
            chunk_overlap=200,
        )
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
        """Load, chunk, classify, extract, register, store and retrieve."""

        # 1. Load the document.
        documents = self.loader.load(file_path)

        if not documents:
            raise ValueError("No content was extracted from the document.")

        full_text = "\n".join(
            document.page_content for document in documents
        )

        if not full_text.strip():
            raise ValueError("The document contains no readable text.")

        # 2. Generate a stable ID for the original document.
        resolved_path = str(Path(file_path).resolve())

        document_id = hashlib.sha256(
            f"{resolved_path}|{full_text}".encode("utf-8")
        ).hexdigest()

        for document in documents:
            document.metadata["document_id"] = document_id

        # 3. Split documents into overlapping chunks.
        chunks = self.chunker.split_documents(documents)

        if not chunks:
            raise ValueError("No chunks were generated from the document.")

        # 4. Classify the complete document.
        classification = self.classifier.classify(full_text)

        # 5. Extract named entities from each chunk.
        entities = []

        for chunk in chunks:
            chunk_entities = self.ner_agent.extract(chunk.page_content)

            for entity in chunk_entities:
                entity["document_id"] = document_id
                entity["chunk_id"] = chunk.metadata["chunk_id"]
                entity["chunk_index"] = chunk.metadata["chunk_index"]
                entity["source"] = chunk.metadata.get("source")
                entity["page"] = chunk.metadata.get("page")

                # Convert chunk-relative offsets to page-relative offsets.
                chunk_start = chunk.metadata.get("start_char", 0)
                entity["start"] += chunk_start
                entity["end"] += chunk_start

            entities.extend(chunk_entities)

        # 6. Register extracted entities.
        registry_result = self.registry.add_entities(entities)

        # 7. Store chunks in ChromaDB.
        storage_result = self.vector_store.add_documents(chunks)

        # 8. Retrieve relevant chunks and evaluate relevance.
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
                metadata = document.metadata

                relevance = self.classifier.classify_relevance(
                    research_query,
                    document.page_content,
                )

                retrieved_documents.append({
                    "source": metadata.get("source", "unknown"),
                    "document_id": metadata.get("document_id"),
                    "chunk_id": metadata.get("chunk_id"),
                    "chunk_index": metadata.get("chunk_index"),
                    "content": document.page_content,

                    # Retrieval information.
                    "retrieval_rank": metadata.get("retrieval_rank"),
                    "retrieval_distance": metadata.get("retrieval_distance"),
                    "retrieval_score_type": metadata.get(
                        "retrieval_score_type"
                    ),

                    # Citation metadata.
                    "title": metadata.get("title"),
                    "author": metadata.get("author"),
                    "url": metadata.get("url"),
                    "doi": metadata.get("doi"),
                    "publication_date": metadata.get("publication_date"),
                    "page": metadata.get("page"),
                    "start_char": metadata.get("start_char"),
                    "end_char": metadata.get("end_char"),

                    "relevance": relevance,
                })

        return {
            "source": file_path,
            "document_id": document_id,
            "classification": classification,
            "entities": entities,
            "entity_registry": registry_result,
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "stored": True,
            "storage": storage_result,
            "retrieved_documents": retrieved_documents,
        }
