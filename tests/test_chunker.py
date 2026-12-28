
from langchain_core.documents import Document

from agents.document_processing.chunker import DocumentChunker


def test_split_documents_into_chunks():
    chunker = DocumentChunker(
        chunk_size=1000,
        chunk_overlap=200,
    )

    document = Document(
        page_content=" ".join(
            f"research_word_{i}" for i in range(300)
        ),
        metadata={
            "source": "research.txt",
            "document_id": "doc-001",
        },
    )

    chunks = chunker.split_documents([document])

    assert len(chunks) > 1

    for index, chunk in enumerate(chunks):
        assert chunk.metadata["document_id"] == "doc-001"
        assert chunk.metadata["chunk_id"]
        assert chunk.metadata["chunk_index"] == index
        assert chunk.metadata["start_char"] >= 0
        assert chunk.metadata["end_char"] > chunk.metadata["start_char"]
        assert len(chunk.page_content) <= 1000


def test_chunk_ids_are_stable():
    chunker = DocumentChunker(
        chunk_size=1000,
        chunk_overlap=200,
    )

    document = Document(
        page_content=" ".join(
            f"research_word_{i}" for i in range(300)
        ),
        metadata={
            "source": "research.txt",
            "document_id": "doc-001",
        },
    )

    first_result = chunker.split_documents([document])
    second_result = chunker.split_documents([document])

    first_ids = [
        chunk.metadata["chunk_id"] for chunk in first_result
    ]

    second_ids = [
        chunk.metadata["chunk_id"] for chunk in second_result
    ]

    assert first_ids == second_ids


def test_chunk_overlap():
    chunker = DocumentChunker(
        chunk_size=1000,
        chunk_overlap=200,
    )

    document = Document(
        page_content=" ".join(
            f"research_word_{i}" for i in range(300)
        ),
        metadata={
            "source": "research.txt",
            "document_id": "doc-001",
        },
    )

    chunks = chunker.split_documents([document])

    assert len(chunks) > 1

    for previous, current in zip(chunks, chunks[1:]):
        assert current.metadata["start_char"] < (
            previous.metadata["end_char"]
        )


def test_chunker_requires_document_id():
    chunker = DocumentChunker()

    document = Document(
        page_content="This is a research document.",
        metadata={"source": "research.txt"},
    )

    try:
        chunker.split_documents([document])
        assert False, "Expected ValueError for missing document_id."
    except ValueError as error:
        assert "document_id" in str(error)
