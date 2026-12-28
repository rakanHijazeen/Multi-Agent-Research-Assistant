
import pytest

from agents.entity_registry.registry import EntityRegistry


@pytest.fixture
def registry(tmp_path):
    storage_path = tmp_path / "entities.json"
    return EntityRegistry(storage_path=str(storage_path))


def test_add_entities(registry):
    entities = [
        {
            "text": "Albert Einstein",
            "type": "PERSON",
            "start": 0,
            "end": 15,
        },
        {
            "text": "Google",
            "type": "ORGANIZATION",
            "start": 20,
            "end": 26,
        },
    ]

    result = registry.add_entities(entities)

    assert result == {"added": 2, "updated": 0}
    assert len(registry.get_all()) == 2


def test_prevent_duplicates(registry):
    entity = {
        "text": "Google",
        "type": "ORGANIZATION",
        "start": 0,
        "end": 6,
    }

    registry.add_entities([entity])
    result = registry.add_entities([entity])

    assert result == {"added": 0, "updated": 0}
    assert len(registry.get_all()) == 1


def test_track_entity_occurrences(registry):
    first_occurrence = {
        "text": "Google",
        "type": "ORGANIZATION",
        "start": 0,
        "end": 6,
        "document_id": "doc-1",
        "chunk_id": "chunk-1",
        "chunk_index": 0,
        "source": "research.pdf",
        "page": 1,
    }

    second_occurrence = {
        "text": "Google",
        "type": "ORGANIZATION",
        "start": 15,
        "end": 21,
        "document_id": "doc-2",
        "chunk_id": "chunk-2",
        "chunk_index": 1,
        "source": "another.pdf",
        "page": 2,
    }

    registry.add_entities([first_occurrence])
    result = registry.add_entities([second_occurrence])

    assert result == {"added": 0, "updated": 1}
    assert len(registry.get_all()) == 1

    entity = registry.get_all()[0]

    assert entity["text"] == "Google"
    assert entity["normalized_text"] == "google"
    assert len(entity["occurrences"]) == 2
    assert entity["occurrences"][0]["document_id"] == "doc-1"
    assert entity["occurrences"][1]["document_id"] == "doc-2"


def test_get_by_type(registry):
    entities = [
        {"text": "Jordan", "type": "LOCATION", "start": 0, "end": 6},
        {"text": "Google", "type": "ORGANIZATION", "start": 10, "end": 16},
        {"text": "London", "type": "LOCATION", "start": 20, "end": 26},
    ]

    registry.add_entities(entities)

    locations = registry.get_by_type("LOCATION")

    assert len(locations) == 2
    assert all(e["type"] == "LOCATION" for e in locations)


def test_search(registry):
    registry.add_entities([
        {"text": "Solar Energy", "type": "TECHNOLOGY", "start": 0, "end": 12},
        {"text": "Jordan", "type": "LOCATION", "start": 20, "end": 26},
    ])

    results = registry.search("solar")

    assert len(results) == 1
    assert results[0]["text"] == "Solar Energy"


def test_save_and_load(registry):
    entity = {
        "text": "Albert Einstein",
        "type": "PERSON",
        "start": 0,
        "end": 15,
        "document_id": "doc-1",
        "chunk_id": "chunk-1",
    }

    registry.add_entities([entity])

    new_registry = EntityRegistry(
        storage_path=str(registry.storage_path)
    )

    assert len(new_registry.get_all()) == 1

    loaded_entity = new_registry.get_all()[0]

    assert loaded_entity["text"] == "Albert Einstein"
    assert loaded_entity["normalized_text"] == "albert einstein"
    assert loaded_entity["canonical_id"]
    assert loaded_entity["occurrences"][0]["document_id"] == "doc-1"


def test_invalid_search(registry):
    with pytest.raises(ValueError):
        registry.search("")


def test_invalid_entities_type(registry):
    with pytest.raises(TypeError):
        registry.add_entities("not a list")


def test_invalid_entity_structure(registry):
    with pytest.raises(ValueError):
        registry.add_entities([
            {"text": "Google", "type": "ORGANIZATION"}
        ])
