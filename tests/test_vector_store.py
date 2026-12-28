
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
            metadata={"source": "solar.txt"},
        ),
        Document(
            page_content=(
                "Electric vehicles use rechargeable batteries "
                "and charging stations."
            ),
            metadata={"source": "ev.txt"},
        ),
        Document(
            page_content=(
                "Water pollution affects rivers, lakes, "
                "and drinking water quality."
            ),
            metadata={"source": "water.txt"},
        ),
    ]

    # Add documents to ChromaDB.
    result = store.add_documents(documents)

    assert result["added"] == 3
    assert result["skipped"] == 0

    # Retrieve documents using semantic search.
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

    # Add the same documents again to test duplicate prevention.
    duplicate_result = store.add_documents(documents)

    assert duplicate_result["added"] == 0
    assert duplicate_result["skipped"] == 3

    store.delete_collection()
