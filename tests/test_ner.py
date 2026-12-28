
import pytest

from agents.ner.ner_agent import NERAgent


@pytest.fixture(scope="module")
def agent():
    return NERAgent()


def test_extract_person(agent):
    text = "Albert Einstein developed important scientific theories."
    entities = agent.extract(text)

    assert any(
        e["type"] == "PERSON" and "Albert Einstein" in e["text"]
        for e in entities
    )


def test_extract_organization(agent):
    text = "Google is a technology company."
    entities = agent.extract(text)

    assert any(
        e["type"] == "ORGANIZATION"
        for e in entities
    )


def test_extract_location(agent):
    text = "The research was conducted in Jordan."
    entities = agent.extract(text)

    assert any(
        e["type"] == "LOCATION" and "Jordan" in e["text"]
        for e in entities
    )


def test_extract_date(agent):
    text = "The research was published in 2024."
    entities = agent.extract(text)

    assert any(
        e["type"] == "DATE" and e["text"] == "2024"
        for e in entities
    )


def test_extract_technology(agent):
    text = "Artificial intelligence and machine learning are widely used."
    entities = agent.extract(text)

    assert any(
        e["type"] == "TECHNOLOGY"
        and e["text"].lower() == "artificial intelligence"
        for e in entities
    )


def test_empty_text_raises_error(agent):
    with pytest.raises(ValueError):
        agent.extract("")


def test_invalid_input_raises_error(agent):
    with pytest.raises(ValueError):
        agent.extract(None)


def test_entity_output_structure(agent):
    entities = agent.extract(
        "Artificial intelligence is used in Jordan in 2024."
    )

    for entity in entities:
        assert entity["type"] in {
            "PERSON",
            "ORGANIZATION",
            "LOCATION",
            "DATE",
            "TECHNOLOGY",
        }

        assert "text" in entity
        assert "start" in entity
        assert "end" in entity
        assert entity["start"] < entity["end"]
