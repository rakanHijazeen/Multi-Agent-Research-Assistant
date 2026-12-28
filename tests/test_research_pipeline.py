
import pytest

from langchain_core.documents import Document

from agents.document_processing.research_pipeline import ResearchPipeline


@pytest.fixture(scope="module")
def pipeline():
    return ResearchPipeline()


def test_end_to_end_solar_document(pipeline):
    result = pipeline.process_document("sample_docs/sample.txt")

    assert result["source"] == "sample_docs/sample.txt"
    assert result["classification"]["label"] == "SOLAR_ENERGY"
    assert isinstance(result["entities"], list)
    assert result["document_count"] == 1
    assert result["stored"] is True


def test_pipeline_extracts_technology(pipeline):
    result = pipeline.process_document("sample_docs/sample.txt")

    assert any(
        entity["type"] == "TECHNOLOGY"
        for entity in result["entities"]
    )


def test_pipeline_rejects_missing_file(pipeline):
    with pytest.raises(FileNotFoundError):
        pipeline.process_document("sample_docs/missing.txt")


def test_pipeline_retrieves_and_classifies_relevant_documents(
    pipeline,
    monkeypatch,
):
    retrieved_document = Document(
        page_content=(
            "Solar panels convert sunlight into electricity "
            "using photovoltaic technology."
        ),
        metadata={"source": "solar_research.txt"},
    )

    monkeypatch.setattr(
        pipeline.vector_store,
        "search",
        lambda query, k: [retrieved_document],
    )

    monkeypatch.setattr(
        pipeline.classifier,
        "classify_relevance",
        lambda query, document: {
            "label": "relevant",
            "score": 2.5,
            "threshold": -10.0,
        },
    )

    result = pipeline.process_document(
        "sample_docs/sample.txt",
        research_query="How do solar panels generate electricity?",
        retrieval_k=3,
    )

    assert len(result["retrieved_documents"]) == 1

    retrieved = result["retrieved_documents"][0]

    assert retrieved["source"] == "solar_research.txt"
    assert retrieved["relevance"]["label"] == "relevant"


def test_pipeline_returns_empty_retrieval_without_query(pipeline):
    result = pipeline.process_document("sample_docs/sample.txt")

    assert result["retrieved_documents"] == []
