
"""Baseline Classification Agent using TF-IDF and cosine similarity."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ClassificationAgent:
    """Classifies research documents into the project's five topics or OTHER."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.topic_descriptions = {
            "SOLAR_ENERGY": (
                "solar energy, solar panels, photovoltaic cells, "
                "sunlight, solar power, electricity generation"
            ),
            "ELECTRIC_VEHICLES": (
                "electric vehicles, electric cars, batteries, "
                "EV charging, electric transportation"
            ),
            "WATER_POLLUTION": (
                "water pollution, contaminated water, wastewater, "
                "water quality, plastic pollution, water contamination"
            ),
            "AI_IN_EDUCATION": (
                "artificial intelligence in education, AI learning, "
                "educational technology, personalized learning, "
                "intelligent tutoring systems"
            ),
            "CYBERSECURITY": (
                "cybersecurity, data protection, cyber attacks, "
                "malware, phishing, network security, privacy, "
                "firewall, firewalls, computer networks, "
                "network protection"
            ),
        }

        self.labels = list(self.topic_descriptions.keys())

        self.label_vectors = self.vectorizer.fit_transform(
            list(self.topic_descriptions.values())
        )

    def classify(self, text: str) -> dict:
        """Return the predicted topic and similarity scores."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        document_vector = self.vectorizer.transform([text])

        similarities = cosine_similarity(
            document_vector,
            self.label_vectors
        )[0]

        best_index = similarities.argmax()
        best_score = float(similarities[best_index])

        predicted_label = self.labels[best_index]

        threshold = 0.10

        if best_score < threshold:
            predicted_label = "OTHER"

        scores = {
            label: float(score)
            for label, score in zip(self.labels, similarities)
        }

        return {
            "label": predicted_label,
            "confidence": best_score,
            "scores": scores,
        }
