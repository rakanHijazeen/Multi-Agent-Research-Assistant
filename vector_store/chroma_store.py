
"""ChromaDB vector store for research documents."""

import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


class ResearchVectorStore:
    """Stores and retrieves research documents using ChromaDB."""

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
        """Add documents without inserting duplicate copies."""

        if not documents:
            raise ValueError("Documents list cannot be empty.")

        unique_documents = {}
        document_ids = []

        for document in documents:
            source = document.metadata.get("source", "unknown")
            page = document.metadata.get("page", 0)

            unique_key = (
                source,
                page,
                document.page_content,
            )

            document_id = hashlib.sha256(
                (
                    f"{source}|{page}|{document.page_content}"
                ).encode("utf-8")
            ).hexdigest()

            if document_id not in unique_documents:
                unique_documents[document_id] = document
                document_ids.append(document_id)

        existing = self.vector_store.get(ids=document_ids)
        existing_ids = set(existing["ids"])

        new_documents = []
        new_ids = []

        for document_id in document_ids:
            if document_id not in existing_ids:
                new_documents.append(
                    unique_documents[document_id]
                )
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
        """Retrieve the most relevant documents."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if k < 1:
            raise ValueError("k must be greater than zero.")

        return self.vector_store.similarity_search(query, k=k)

    def delete_collection(self):
        """Delete the current collection."""

        self.vector_store.delete_collection()
