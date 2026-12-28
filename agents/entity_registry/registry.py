
"""Entity Registry for storing and managing extracted entities."""

import json
from pathlib import Path


class EntityRegistry:
    """Stores unique entities extracted by the NER Agent."""

    def __init__(self, storage_path="data/entity_registry.json"):
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)

        self.entities = []
        self.load()

    def add_entities(self, entities):
        """Add entities while avoiding duplicates."""

        if not isinstance(entities, list):
            raise TypeError("Entities must be provided as a list.")

        added_count = 0

        for entity in entities:
            required_fields = {"text", "type", "start", "end"}

            if not required_fields.issubset(entity):
                raise ValueError("Entity is missing required fields.")

            key = (
                entity["text"].strip().lower(),
                entity["type"],
            )

            exists = any(
                (
                    existing["text"].strip().lower(),
                    existing["type"],
                ) == key
                for existing in self.entities
            )

            if not exists:
                self.entities.append(entity)
                added_count += 1

        self.save()
        return added_count

    def get_all(self):
        """Return all registered entities."""
        return self.entities

    def get_by_type(self, entity_type):
        """Return entities filtered by type."""

        return [
            entity
            for entity in self.entities
            if entity["type"] == entity_type
        ]

    def search(self, keyword):
        """Search entities by text."""

        if not isinstance(keyword, str) or not keyword.strip():
            raise ValueError("Keyword must be a non-empty string.")

        keyword = keyword.lower()

        return [
            entity
            for entity in self.entities
            if keyword in entity["text"].lower()
        ]

    def save(self):
        """Save entities to a JSON file."""

        with self.storage_path.open("w", encoding="utf-8") as file:
            json.dump(
                self.entities,
                file,
                ensure_ascii=False,
                indent=4,
            )

    def load(self):
        """Load previously stored entities."""

        if self.storage_path.exists():
            with self.storage_path.open(
                "r",
                encoding="utf-8-sig"
            ) as file:
                self.entities = json.load(file)
        else:
            self.entities = []
