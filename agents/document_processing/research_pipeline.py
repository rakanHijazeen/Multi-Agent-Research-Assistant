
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

    @staticmethod
    def _build_retrieved_citation(metadata):
        """Build citation information from retrieved chunk metadata."""

        authors = metadata.get("citation_authors")

        if isinstance(authors, list):
            author_text = ", ".join(authors)
        else:
            author_text = (
                metadata.get("author")
                or metadata.get("citation_author")
            )

        title = (
            metadata.get("citation_title")
            or metadata.get("title")
        )

        year = (
            metadata.get("citation_year")
            or metadata.get("publication_year")
        )

        doi = (
            metadata.get("citation_doi")
            or metadata.get("doi")
        )

        url = (
            metadata.get("citation_url")
            or metadata.get("url")
        )

        citation = None

        if any([author_text, title, year, doi, url]):
            author_text = author_text or "Unknown author"
            title = title or "Untitled document"
            year_text = str(year) if year else "n.d."

            citation = (
                f"{author_text} ({year_text}). {title}."
            )

            if doi:
                citation += f" DOI: {doi}"
            elif url:
                citation += f" URL: {url}"

        return {
            "citation": citation,
            "citation_title": title,
            "citation_authors": author_text,
            "citation_year": year,
            "citation_doi": doi,
            "citation_url": url,
        }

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

                citation_metadata = self._build_retrieved_citation(
                    metadata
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

                    # Citation information.
                    **citation_metadata,

                    # Source location.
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

    def process_knowledge_base(
        self,
        research_query=None,
        retrieval_k=3,
    ):
        """Process all research documents in the knowledge base."""

        knowledge_base_path = self.loader.knowledge_base_path

        if not knowledge_base_path.exists():
            raise FileNotFoundError(
                f"Knowledge Base not found: {knowledge_base_path}"
            )

        files = sorted(
            file
            for file in knowledge_base_path.rglob("*")
            if file.is_file()
            and file.suffix.lower() in {".pdf", ".txt"}
        )

        if not files:
            raise ValueError(
                "No research documents found in Knowledge Base."
            )

        results = []
        folder_summary = {}
        classification_summary = {}

        total_chunks = 0
        total_entities = 0
        total_added = 0
        total_skipped = 0

        for file_path in files:
            result = self.process_document(
                str(file_path),
                research_query=research_query,
                retrieval_k=retrieval_k,
            )

            results.append(result)

            folder_name = file_path.parent.name
            folder_summary[folder_name] = (
                folder_summary.get(folder_name, 0) + 1
            )

            classification = result["classification"]["label"]
            classification_summary[classification] = (
                classification_summary.get(classification, 0) + 1
            )

            total_chunks += result["chunk_count"]
            total_entities += len(result["entities"])

            total_added += result["storage"]["added"]
            total_skipped += result["storage"]["skipped"]

        return {
            "knowledge_base_path": str(knowledge_base_path),
            "document_count": len(results),
            "chunk_count": total_chunks,
            "entity_count": total_entities,
            "folder_summary": folder_summary,
            "classification_summary": classification_summary,
            "storage": {
                "added": total_added,
                "skipped": total_skipped,
            },
            "registry_entity_count": len(self.registry.get_all()),
            "documents": results,
        }
