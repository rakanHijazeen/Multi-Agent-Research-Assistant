
from pathlib import Path

import pytest

from langchain_core.documents import Document

from agents.document_processing.research_pipeline import ResearchPipeline
from agents.document_processing.loaders import DocumentLoader


@pytest.fixture(scope="module")
def pipeline():
    return ResearchPipeline()


def test_end_to_end_solar_document(pipeline):
    result = pipeline.process_document("sample_docs/sample.txt")

    assert result["source"] == "sample_docs/sample.txt"
    assert result["classification"]["label"] == "SOLAR_ENERGY"
    assert isinstance(result["entities"], list)
    assert result["document_count"] == 1
    assert result["chunk_count"] >= 1
    assert result["stored"] is True
    assert result["document_id"]


def test_pipeline_extracts_technology(pipeline):
    result = pipeline.process_document("sample_docs/sample.txt")

    assert any(
        entity["type"] == "TECHNOLOGY"
        for entity in result["entities"]
    )


def test_pipeline_rejects_missing_file(pipeline):
    with pytest.raises(FileNotFoundError):
        pipeline.process_document("sample_docs/missing.txt")


def test_document_loader_adds_research_metadata(tmp_path):
    sample_file = tmp_path / "research.txt"
    sample_file.write_text(
        "Artificial intelligence supports research.",
        encoding="utf-8",
    )

    loader = DocumentLoader()
    documents = loader.load(str(sample_file))

    assert len(documents) == 1

    metadata = documents[0].metadata

    assert metadata["source"] == str(sample_file.resolve())
    assert metadata["file_type"] == "txt"
    assert metadata["title"] == "research"
    assert "processed_at" in metadata

    expected_fields = [
        "author",
        "url",
        "doi",
        "publication_date",
        "section",
        "language",
        "tenant_id",
        "project_id",
    ]

    for field in expected_fields:
        assert field in metadata


def test_pipeline_retrieves_and_classifies_relevant_documents(
    pipeline,
    monkeypatch,
):
    retrieved_document = Document(
        page_content=(
            "Solar panels convert sunlight into electricity "
            "using photovoltaic technology."
        ),
        metadata={
            "source": "solar_research.txt",
            "document_id": "doc-123",
            "chunk_id": "chunk-123",
            "chunk_index": 0,
        },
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
    assert retrieved["document_id"] == "doc-123"
    assert retrieved["chunk_id"] == "chunk-123"
    assert retrieved["chunk_index"] == 0
    assert retrieved["relevance"]["label"] == "relevant"


def test_pipeline_returns_empty_retrieval_without_query(pipeline):
    result = pipeline.process_document("sample_docs/sample.txt")

    assert result["retrieved_documents"] == []


def test_process_knowledge_base(pipeline, tmp_path, monkeypatch):
    topics = [
        "solar_energy",
        "electric_vehicles",
        "water_pollution",
        "ai_in_education",
        "cybersecurity",
    ]

    for topic in topics:
        topic_folder = tmp_path / topic
        topic_folder.mkdir()

        for index in range(1, 4):
            (topic_folder / f"paper_{index}.pdf").touch()

    monkeypatch.setattr(
        pipeline.loader,
        "knowledge_base_path",
        tmp_path,
    )

    def fake_process_document(
        file_path,
        research_query=None,
        retrieval_k=3,
    ):
        topic = Path(file_path).parent.name

        labels = {
            "solar_energy": "SOLAR_ENERGY",
            "electric_vehicles": "ELECTRIC_VEHICLES",
            "water_pollution": "WATER_POLLUTION",
            "ai_in_education": "AI_IN_EDUCATION",
            "cybersecurity": "CYBERSECURITY",
        }

        return {
            "classification": {"label": labels[topic]},
            "chunk_count": 10,
            "entities": [{"text": "Example"}],
            "storage": {"added": 10, "skipped": 0},
        }

    monkeypatch.setattr(
        pipeline,
        "process_document",
        fake_process_document,
    )

    result = pipeline.process_knowledge_base()

    assert result["document_count"] == 15
    assert result["chunk_count"] == 150
    assert result["entity_count"] == 15
    assert result["storage"]["added"] == 150
    assert result["storage"]["skipped"] == 0

    assert result["registry_entity_count"] == len(
        pipeline.registry.get_all()
    )

    for topic in topics:
        assert result["folder_summary"][topic] == 3

    assert len(result["classification_summary"]) == 5
