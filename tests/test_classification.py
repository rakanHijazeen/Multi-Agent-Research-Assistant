
"""Tests for topic and relevance classification."""

import pytest

from agents.classification.classifier import ClassificationAgent


@pytest.fixture(scope="module")
def agent():
    """Create one ClassificationAgent for all tests in this module."""
    return ClassificationAgent()


# -----------------------------------------
# Topic Classification Tests
# -----------------------------------------

@pytest.mark.parametrize(
    "text, expected_label",
    [
        (
            "Solar panels convert sunlight into electricity using photovoltaic cells.",
            "SOLAR_ENERGY",
        ),
        (
            "Electric vehicles use rechargeable batteries and charging stations.",
            "ELECTRIC_VEHICLES",
        ),
        (
            "Water pollution is caused by plastic waste and contaminated wastewater.",
            "WATER_POLLUTION",
        ),
        (
            "Artificial intelligence supports personalized learning and educational technology.",
            "AI_IN_EDUCATION",
        ),
        (
            "Cybersecurity protects computer networks from malware and phishing attacks.",
            "CYBERSECURITY",
        ),
        (
            "The history of ancient Roman architecture and buildings.",
            "OTHER",
        ),
    ],
)
def test_classification_topics(agent, text, expected_label):
    result = agent.classify(text)

    assert result["label"] == expected_label
    assert "confidence" in result
    assert "scores" in result


def test_empty_text_raises_error(agent):
    with pytest.raises(ValueError):
        agent.classify("")


def test_invalid_input_raises_error(agent):
    with pytest.raises(ValueError):
        agent.classify(None)


# -----------------------------------------
# Relevance Classification Tests
# -----------------------------------------

def test_relevant_document_with_strong_match(agent):
    result = agent.classify_relevance(
        "How does solar energy generate renewable electricity?",
        "Solar energy generates electricity using solar panels and photovoltaic cells.",
    )

    assert result["label"] == "relevant"
    assert isinstance(result["score"], float)


def test_relevant_document(agent):
    result = agent.classify_relevance(
        "How do electric vehicles use batteries?",
        "Electric vehicles use rechargeable batteries to power their electric motors.",
    )

    assert result["label"] == "relevant"


def test_partially_related_document_returns_binary_label(agent):
    result = agent.classify_relevance(
        "How do solar panels generate electricity?",
        "Electricity consumption is increasing in modern cities.",
    )

    assert result["label"] in ["relevant", "irrelevant"]


def test_irrelevant_document(agent):
    result = agent.classify_relevance(
        "How do solar panels generate electricity?",
        "Ancient Roman architecture used columns and stone buildings.",
    )

    assert result["label"] == "irrelevant"


def test_empty_query_raises_error(agent):
    with pytest.raises(ValueError):
        agent.classify_relevance(
            "",
            "Solar panels convert sunlight into electricity.",
        )


def test_empty_document_raises_error(agent):
    with pytest.raises(ValueError):
        agent.classify_relevance(
            "How do solar panels generate electricity?",
            "",
        )


def test_invalid_relevance_input_raises_error(agent):
    with pytest.raises(ValueError):
        agent.classify_relevance(
            None,
            "Solar panels convert sunlight into electricity.",
        )
