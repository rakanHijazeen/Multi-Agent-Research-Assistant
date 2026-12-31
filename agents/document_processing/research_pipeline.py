
"""Integration pipeline for Role A research agents."""

import hashlib
from pathlib import Path

from agents.classification.classifier import ClassificationAgent
from agents.ner.ner_agent import NERAgent
from agents.document_processing.loaders import DocumentLoader
from agents.document_processing.chunker import DocumentChunker
from agents.entity_registry.registry import EntityRegistry
from vector_store.chroma_store import ResearchVectorStore

from orchestration.adapter import (
    to_entities,
    to_retrieved_document,
    compute_run_classification,
)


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
        """Build citation information from chunk metadata."""

        authors = (
            metadata.get("citation_authors")
            or metadata.get("authors")
        )

        if isinstance(authors, list):
            author_text = ", ".join(str(author) for author in authors)
        else:
            author_text = authors or metadata.get("author")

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

        citation_parts = []

        if author_text:
            citation_parts.append(author_text)

        if year:
            citation_parts.append(f"({year})")

        if title:
            citation_parts.append(f"{title}.")

        if doi:
            citation_parts.append(f"DOI: {doi}")
        elif url:
            citation_parts.append(f"URL: {url}")

        citation = " ".join(citation_parts) if citation_parts else None

        try:
            citation_year = int(year) if year is not None else None
        except (TypeError, ValueError):
            citation_year = None

        return {
            "citation": citation,
            "citation_title": title,
            "citation_authors": author_text,
            "citation_year": citation_year,
            "citation_doi": doi,
            "citation_url": url,
        }

    def _register_entities(self, entities):
        """Register entities and attach their canonical IDs to mentions."""

        registry_result = self.registry.add_entities(entities)

        for entity in entities:
            entity["canonical_id"] = (
                self.registry.create_canonical_id(
                    entity["text"],
                    entity["type"],
                )
            )

        return registry_result

    def run_query(self, query: str) -> dict:
        """Search the existing ChromaDB collection and process retrieved chunks."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        query = query.strip()

        # 1. Retrieve existing chunks from ChromaDB.
        retrieved = self.vector_store.search(query, k=3)

        entities = []
        retrieved_documents = []

        # 2. Classify and extract entities from retrieved chunks.
        for document in retrieved:
            metadata = document.metadata
            content = document.page_content

            document_id = metadata.get("document_id")
            chunk_id = metadata.get("chunk_id")

            # Topic classification.
            topic_result = self.classifier.classify(content)

            # Query-document relevance classification.
            relevance_result = self.classifier.classify_relevance(
                query,
                content,
            )

            # Named Entity Recognition.
            ner_results = self.ner_agent.extract(content)

            chunk_entities = to_entities(
                ner_results,
                document_id,
                chunk_id,
            )

            # Convert chunk-relative offsets to page-relative offsets.
            chunk_start = metadata.get("start_char", 0)

            for entity in chunk_entities:
                entity["start"] += chunk_start
                entity["end"] += chunk_start

                entity["chunk_index"] = metadata.get("chunk_index")
                entity["source"] = metadata.get("source")
                entity["page"] = metadata.get("page")

            entities.extend(chunk_entities)

            # Build the retrieved document using the shared schema.
            rank = metadata.get(
                "retrieval_rank",
                len(retrieved_documents) + 1,
            )

            distance = metadata.get("retrieval_distance", 0.0)

            retrieved_record = to_retrieved_document(
                hit_metadata=metadata,
                content=content,
                rank=rank,
                distance=distance,
                topic_result=topic_result,
                relevance_result=relevance_result,
            )

            retrieved_documents.append(retrieved_record)

        # 3. Register extracted entities.
        if entities:
            self._register_entities(entities)

        # 4. Determine the overall research topic.
        run_classification = compute_run_classification(
            retrieved_documents
        )

        if run_classification is None:
            run_classification = self.classifier.classify(query)

        # 5. Return exactly the five keys required by Role B.
        return {
            "query": query,
            "research_topic": run_classification["label"],
            "classification": run_classification,
            "entities": entities,
            "retrieved_documents": retrieved_documents,
        }

    def process_document(
        self,
        file_path,
        research_query=None,
        retrieval_k=3,
    ):
        """Load, chunk, classify, extract, register, store and retrieve."""

        if research_query is not None:
            if (
                not isinstance(research_query, str)
                or not research_query.strip()
            ):
                raise ValueError(
                    "Research query must be a non-empty string."
                )

        # 1. Load document.
        documents = self.loader.load(file_path)

        if not documents:
            raise ValueError(
                "No content was extracted from the document."
            )

        full_text = "\n".join(
            document.page_content for document in documents
        )

        if not full_text.strip():
            raise ValueError(
                "The document contains no readable text."
            )

        # 2. Generate stable document ID.
        resolved_path = str(Path(file_path).resolve())

        document_id = hashlib.sha256(
            f"{resolved_path}|{full_text}".encode("utf-8")
        ).hexdigest()

        for document in documents:
            document.metadata["document_id"] = document_id

        # 3. Split document into chunks.
        chunks = self.chunker.split_documents(documents)

        if not chunks:
            raise ValueError("No chunks were generated.")

        # 4. Classify the complete document.
        document_classification = self.classifier.classify(full_text)

        # 5. Classify each chunk and extract its entities.
        chunk_classifications = []
        entities = []

        for chunk in chunks:
            chunk_text = chunk.page_content

            topic_result = self.classifier.classify(chunk_text)

            chunk_classifications.append({
                "document_id": document_id,
                "chunk_id": chunk.metadata["chunk_id"],
                "chunk_index": chunk.metadata["chunk_index"],
                "classification": topic_result,
            })

            ner_results = self.ner_agent.extract(chunk_text)

            chunk_entities = to_entities(
                ner_results,
                document_id,
                chunk.metadata["chunk_id"],
            )

            # Convert chunk-relative offsets to page-relative offsets.
            chunk_start = chunk.metadata.get("start_char", 0)

            for entity in chunk_entities:
                entity["start"] += chunk_start
                entity["end"] += chunk_start

                entity["chunk_index"] = chunk.metadata.get("chunk_index")
                entity["source"] = chunk.metadata.get("source")
                entity["page"] = chunk.metadata.get("page")

            entities.extend(chunk_entities)

        # 6. Register entities and attach canonical IDs.
        registry_result = self._register_entities(entities)

        # 7. Store chunks in ChromaDB.
        storage_result = self.vector_store.add_documents(chunks)

        # 8. Retrieve chunks when a research query is provided.
        retrieved_documents = []

        if research_query is not None:
            retrieved = self.vector_store.search(
                research_query,
                k=retrieval_k,
            )

            for document in retrieved:
                metadata = document.metadata

                topic_result = self.classifier.classify(
                    document.page_content
                )

                relevance_result = self.classifier.classify_relevance(
                    research_query,
                    document.page_content,
                )

                rank = metadata.get(
                    "retrieval_rank",
                    len(retrieved_documents) + 1,
                )
                distance = metadata.get("retrieval_distance", 0.0)

                retrieved_record = to_retrieved_document(
                    hit_metadata=metadata,
                    content=document.page_content,
                    rank=rank,
                    distance=distance,
                    topic_result=topic_result,
                    relevance_result=relevance_result,
                )

                retrieved_documents.append(retrieved_record)

        # 9. Determine run-level classification.
        run_classification = compute_run_classification(
            retrieved_documents
        )

        if run_classification is None:
            run_classification = document_classification

        return {
            "query": research_query or "",
            "research_topic": run_classification["label"],
            "classification": run_classification,
            "entities": entities,
            "retrieved_documents": retrieved_documents,

            "source": str(file_path),
            "document_id": document_id,
            "document_classification": document_classification,
            "chunk_classifications": chunk_classifications,
            "entity_registry": registry_result,
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "stored": True,
            "storage": storage_result,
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

            # Support both the new pipeline output and older test results.
            document_classification = result.get(
                "document_classification",
                result.get("classification", {}),
            )

            label = document_classification.get("label", "OTHER")

            classification_summary[label] = (
                classification_summary.get(label, 0) + 1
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
