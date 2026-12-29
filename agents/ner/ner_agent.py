
"""NER Agent for extracting entities from research documents."""

import re
from transformers import pipeline


class NERAgent:
    """Extracts people, organizations, locations, dates and technologies."""

    MODEL_NAME = "dslim/bert-base-NER"

    TECHNOLOGY_TERMS = {
        "solar panel",
        "solar panels",
        "photovoltaic cells",
        "electric vehicle",
        "electric vehicles",
        "lithium-ion battery",
        "lithium-ion batteries",
        "artificial intelligence",
        "machine learning",
        "deep learning",
        "neural network",
        "neural networks",
        "chatgpt",
        "gpt-4",
        "transformer model",
        "transformer models",
        "solar energy",
        "renewable energy",
        "electric motor",
        "charging station",
        "charging stations",
        "encryption",
        "firewall",
        "firewalls",
        "blockchain",
        "cloud computing",
        "phishing",
    }

    DATE_PATTERN = re.compile(
        r"\b(?:"
        r"\d{1,2}\s+(?:January|February|March|April|May|June|July|"
        r"August|September|October|November|December)\s+\d{4}"
        r"|(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{1,2},?\s+\d{4}"
        r"|\d{4}"
        r"|\d{1,2}/\d{1,2}/\d{4}"
        r")\b",
        re.IGNORECASE,
    )

    def __init__(self, model_name=None):
        self.model_name = model_name or self.MODEL_NAME

        self.ner_pipeline = pipeline(
            "ner",
            model=self.model_name,
            aggregation_strategy="simple",
            device=-1,
        )

    def _merge_adjacent_entities(self, entities, text):
        """Merge adjacent same-type entities split by the tokenizer."""

        if not entities:
            return []

        entities = sorted(
            entities,
            key=lambda item: (item["start"], item["end"]),
        )

        merged = []

        for entity in entities:
            current = entity.copy()

            if merged:
                previous = merged[-1]

                same_type = previous["type"] == current["type"]
                adjacent_or_overlapping = (
                    current["start"] <= previous["end"]
                )

                if same_type and adjacent_or_overlapping:
                    previous["end"] = max(
                        previous["end"],
                        current["end"],
                    )
                    previous["text"] = text[
                        previous["start"]:previous["end"]
                    ]

                    previous["score"] = max(
                        previous["score"],
                        current["score"],
                    )
                    continue

            merged.append(current)

        return merged

    def extract(self, text: str) -> list:
        """Extract entities and return them in a unified format."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        entities = []

        # Extract people, organizations and locations using BERT.
        model_results = self.ner_pipeline(text)

        label_mapping = {
            "PER": "PERSON",
            "ORG": "ORGANIZATION",
            "LOC": "LOCATION",
        }

        for item in model_results:
            entity_type = label_mapping.get(item["entity_group"])

            if entity_type:
                start = item["start"]
                end = item["end"]

                # Use the original text to avoid WordPiece artifacts
                # such as ##hen or ##ilfrid.
                entities.append({
                    "text": text[start:end],
                    "type": entity_type,
                    "start": start,
                    "end": end,
                    "score": float(item["score"]),
                    "method": "transformer",
                })

        # Merge adjacent fragments of the same entity type.
        entities = self._merge_adjacent_entities(entities, text)

        # Extract dates using regular expressions.
        for match in self.DATE_PATTERN.finditer(text):
            entities.append({
                "text": match.group(),
                "type": "DATE",
                "start": match.start(),
                "end": match.end(),
                "score": None,
                "method": "rule",
            })

        # Extract technology terms using a dictionary.
        lower_text = text.lower()

        for term in self.TECHNOLOGY_TERMS:
            pattern = re.compile(
                r"(?<!\w)" + re.escape(term) + r"(?!\w)",
                re.IGNORECASE,
            )

            for match in pattern.finditer(lower_text):
                entities.append({
                    "text": text[match.start():match.end()],
                    "type": "TECHNOLOGY",
                    "start": match.start(),
                    "end": match.end(),
                    "score": None,
                    "method": "dictionary",
                })

        # Remove duplicate entities.
        unique_entities = {}

        for entity in entities:
            key = (
                entity["start"],
                entity["end"],
                entity["type"],
            )
            unique_entities[key] = entity

        return sorted(
            unique_entities.values(),
            key=lambda item: (item["start"], item["end"]),
        )
