
import pytest

from agents.classification.classifier import ClassificationAgent


@pytest.fixture
def agent():
    return ClassificationAgent()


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
    assert isinstance(result["confidence"], float)
    assert set(result["scores"].keys()) == {
        "SOLAR_ENERGY",
        "ELECTRIC_VEHICLES",
        "WATER_POLLUTION",
        "AI_IN_EDUCATION",
        "CYBERSECURITY",
    }


def test_empty_text_raises_error(agent):
    with pytest.raises(ValueError):
        agent.classify("")


def test_invalid_input_raises_error(agent):
    with pytest.raises(ValueError):
        agent.classify(None)
