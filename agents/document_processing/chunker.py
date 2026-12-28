
"""Document chunking for research files."""

import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:
    """Splits loaded documents into overlapping chunks."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be non-negative and smaller than chunk_size."
            )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )

    def split_documents(self, documents: list) -> list:
        """Split documents and generate stable chunk IDs."""

        chunks = []

        for document in documents:
            document_id = document.metadata.get("document_id")

            if not document_id:
                raise ValueError(
                    "Each document must have a document_id before chunking."
                )

            split_docs = self.splitter.split_documents([document])

            for index, chunk in enumerate(split_docs):
                start_index = chunk.metadata.get("start_index", 0)

                chunk_id = hashlib.sha256(
                    (
                        f"{document_id}|"
                        f"{chunk.metadata.get('page', 0)}|"
                        f"{start_index}|"
                        f"{chunk.page_content}"
                    ).encode("utf-8")
                ).hexdigest()

                chunk.metadata.update({
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "chunk_index": index,
                    "start_char": start_index,
                    "end_char": start_index + len(chunk.page_content),
                })

                chunks.append(chunk)

        return chunks
