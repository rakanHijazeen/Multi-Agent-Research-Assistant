
import pytest

from langchain_core.documents import Document

from vector_store.chroma_store import ResearchVectorStore


def test_chroma_add_and_retrieve_documents(tmp_path):
    store = ResearchVectorStore(
        persist_directory=str(tmp_path / "test_chroma"),
        collection_name="test_research_documents",
    )

    documents = [
        Document(
            page_content=(
                "Solar panels use photovoltaic cells "
                "to convert sunlight into electricity."
            ),
            metadata={
                "source": "solar.txt",
                "document_id": "doc-solar",
                "chunk_id": "chunk-solar",
                "chunk_index": 0,
            },
        ),
        Document(
            page_content=(
                "Electric vehicles use rechargeable batteries "
                "and charging stations."
            ),
            metadata={
                "source": "ev.txt",
                "document_id": "doc-ev",
                "chunk_id": "chunk-ev",
                "chunk_index": 0,
            },
        ),
        Document(
            page_content=(
                "Water pollution affects rivers, lakes, "
                "and drinking water quality."
            ),
            metadata={
                "source": "water.txt",
                "document_id": "doc-water",
                "chunk_id": "chunk-water",
                "chunk_index": 0,
            },
        ),
    ]

    # Add document chunks to ChromaDB.
    result = store.add_documents(documents)

    assert result["added"] == 3
    assert result["skipped"] == 0

    # Retrieve chunks using semantic search.
    retrieved = store.search(
        "How do photovoltaic panels generate electricity from sunlight?",
        k=3,
    )

    assert len(retrieved) == 3

    sources = [
        document.metadata["source"]
        for document in retrieved
    ]

    assert "solar.txt" in sources

    # Verify that chunk metadata is preserved.
    solar_document = next(
        document for document in retrieved
        if document.metadata["source"] == "solar.txt"
    )

    assert solar_document.metadata["document_id"] == "doc-solar"
    assert solar_document.metadata["chunk_id"] == "chunk-solar"
    assert solar_document.metadata["chunk_index"] == 0

    # Add the same chunks again to test duplicate prevention.
    duplicate_result = store.add_documents(documents)

    assert duplicate_result["added"] == 0
    assert duplicate_result["skipped"] == 3

    store.delete_collection()


def test_chroma_rejects_chunks_without_chunk_id(tmp_path):
    store = ResearchVectorStore(
        persist_directory=str(tmp_path / "test_chroma_missing_id"),
        collection_name="test_missing_chunk_id",
    )

    document = Document(
        page_content="This document has no chunk ID.",
        metadata={"source": "test.txt"},
    )

    with pytest.raises(ValueError, match="missing chunk_id"):
        store.add_documents([document])

    store.delete_collection()
