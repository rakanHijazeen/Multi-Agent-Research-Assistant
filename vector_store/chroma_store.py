
"""ChromaDB vector store for research documents."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


class ResearchVectorStore:
    """Stores and retrieves research document chunks using ChromaDB."""

    def __init__(
        self,
        persist_directory="vector_store/chroma_db",
        collection_name="research_documents",
    ):
        self.persist_directory = str(Path(persist_directory))
        self.collection_name = collection_name

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )

    def add_documents(self, documents):
        """Add document chunks without inserting duplicates."""

        if not documents:
            raise ValueError("Documents list cannot be empty.")

        unique_documents = {}

        for document in documents:
            unique_id = document.metadata.get("chunk_id")

            if not unique_id:
                raise ValueError("Document chunk is missing chunk_id.")

            if unique_id not in unique_documents:
                # ChromaDB metadata cannot contain None values.
                clean_metadata = {
                    key: value
                    for key, value in document.metadata.items()
                    if value is not None
                }

                clean_document = Document(
                    page_content=document.page_content,
                    metadata=clean_metadata,
                )

                unique_documents[unique_id] = clean_document

        document_ids = list(unique_documents.keys())

        existing = self.vector_store.get(ids=document_ids)
        existing_ids = set(existing["ids"])

        new_documents = []
        new_ids = []

        for document_id, document in unique_documents.items():
            if document_id not in existing_ids:
                new_documents.append(document)
                new_ids.append(document_id)

        if not new_documents:
            return {
                "added": 0,
                "skipped": len(document_ids),
            }

        self.vector_store.add_documents(
            documents=new_documents,
            ids=new_ids,
        )

        return {
            "added": len(new_documents),
            "skipped": len(document_ids) - len(new_documents),
        }

    def search(self, query, k=3):
        """Retrieve chunks with their distance and retrieval rank."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer.")

        results = self.vector_store.similarity_search_with_score(
            query,
            k=k,
        )

        retrieved_documents = []

        for rank, (document, distance) in enumerate(results, start=1):
            metadata = dict(document.metadata)

            metadata["retrieval_rank"] = rank
            metadata["retrieval_distance"] = float(distance)
            metadata["retrieval_score_type"] = "chroma_distance"

            retrieved_documents.append(
                Document(
                    page_content=document.page_content,
                    metadata=metadata,
                )
            )

        return retrieved_documents

    def delete_collection(self):
        """Delete the current collection."""

        self.vector_store.delete_collection()
