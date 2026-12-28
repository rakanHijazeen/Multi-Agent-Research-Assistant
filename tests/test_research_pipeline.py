
import pytest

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
