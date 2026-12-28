
"""Entity Registry for storing and managing extracted entities."""

import hashlib
import json
from pathlib import Path


class EntityRegistry:
    """Stores unique entities and tracks their source occurrences."""

    def __init__(self, storage_path="data/entity_registry.json"):
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)

        self.entities = []
        self.load()

    @staticmethod
    def normalize_text(text):
        """Normalize entity text for consistent matching."""
        return " ".join(text.strip().lower().split())

    @classmethod
    def create_canonical_id(cls, text, entity_type):
        """Create a stable ID for an entity."""
        normalized = cls.normalize_text(text)
        value = f"{entity_type}|{normalized}"

        return hashlib.sha256(
            value.encode("utf-8")
        ).hexdigest()

    def add_entities(self, entities):
        """Add entities and preserve all source occurrences."""

        if not isinstance(entities, list):
            raise TypeError("Entities must be provided as a list.")

        added_count = 0
        updated_count = 0

        for entity in entities:
            required_fields = {"text", "type", "start", "end"}

            if not isinstance(entity, dict):
                raise TypeError("Each entity must be a dictionary.")

            if not required_fields.issubset(entity):
                raise ValueError("Entity is missing required fields.")

            normalized = self.normalize_text(entity["text"])
            entity_type = entity["type"]

            canonical_id = self.create_canonical_id(
                entity["text"],
                entity_type,
            )

            occurrence = {
                "document_id": entity.get("document_id"),
                "chunk_id": entity.get("chunk_id"),
                "chunk_index": entity.get("chunk_index"),
                "source": entity.get("source"),
                "page": entity.get("page"),
                "start": entity["start"],
                "end": entity["end"],
                "score": entity.get("score"),
                "method": entity.get("method"),
            }

            existing = next(
                (
                    item for item in self.entities
                    if item.get("canonical_id") == canonical_id
                ),
                None,
            )

            if existing is None:
                self.entities.append({
                    "canonical_id": canonical_id,
                    "text": entity["text"],
                    "normalized_text": normalized,
                    "type": entity_type,
                    "occurrences": [occurrence],
                })
                added_count += 1

            else:
                if occurrence not in existing["occurrences"]:
                    existing["occurrences"].append(occurrence)
                    updated_count += 1

        self.save()

        return {
            "added": added_count,
            "updated": updated_count,
        }

    def get_all(self):
        """Return all registered entities."""
        return self.entities

    def get_by_type(self, entity_type):
        """Return entities filtered by type."""
        return [
            entity for entity in self.entities
            if entity["type"] == entity_type
        ]

    def search(self, keyword):
        """Search entities by normalized text."""

        if not isinstance(keyword, str) or not keyword.strip():
            raise ValueError("Keyword must be a non-empty string.")

        keyword = self.normalize_text(keyword)

        return [
            entity for entity in self.entities
            if keyword in entity["normalized_text"]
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
        """Load entities and migrate older registry entries."""

        if not self.storage_path.exists():
            self.entities = []
            return

        with self.storage_path.open(
            "r",
            encoding="utf-8-sig",
        ) as file:
            loaded_entities = json.load(file)

        self.entities = []

        for entity in loaded_entities:
            if "canonical_id" in entity and "occurrences" in entity:
                self.entities.append(entity)
                continue

            # Migrate entities saved using the previous registry format.
            normalized = self.normalize_text(entity["text"])
            canonical_id = self.create_canonical_id(
                entity["text"],
                entity["type"],
            )

            self.entities.append({
                "canonical_id": canonical_id,
                "text": entity["text"],
                "normalized_text": normalized,
                "type": entity["type"],
                "occurrences": [{
                    "document_id": None,
                    "chunk_id": None,
                    "chunk_index": None,
                    "source": None,
                    "page": None,
                    "start": entity.get("start"),
                    "end": entity.get("end"),
                    "score": entity.get("score"),
                    "method": entity.get("method"),
                }],
            })
