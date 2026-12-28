
"""Classification Agent for research topic and relevance classification."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import CrossEncoder
from langchain_core.runnables import RunnableLambda


class ClassificationAgent:
    """Classifies research documents by topic and relevance."""

    RELEVANT = "relevant"
    NOT_RELEVANT = "irrelevant"

    RELEVANCE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Preliminary threshold based on our initial experiments.
    RELEVANCE_THRESHOLD = -10.0

    def __init__(self):
        # Topic classification using TF-IDF.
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

        # Cross-Encoder for query-document relevance scoring.
        self.relevance_model = CrossEncoder(
            self.RELEVANCE_MODEL
        )

        # LCEL chain for topic classification.
        self.topic_classification_chain = RunnableLambda(
            self._classify_topic
        )

        # LCEL chain for query-document relevance classification.
        self.relevance_classification_chain = RunnableLambda(
            self._classify_relevance
        )

    def _classify_topic(self, text: str) -> dict:
        """Internal topic classification logic."""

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

    def _classify_relevance(self, inputs: dict) -> dict:
        """Internal query-document relevance classification logic."""

        query = inputs.get("query")
        document = inputs.get("document")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if not isinstance(document, str) or not document.strip():
            raise ValueError("Document must be a non-empty string.")

        score = float(
            self.relevance_model.predict(
                [(query, document)]
            )[0]
        )

        label = (
            self.RELEVANT
            if score > self.RELEVANCE_THRESHOLD
            else self.NOT_RELEVANT
        )

        return {
            "label": label,
            "score": score,
            "threshold": self.RELEVANCE_THRESHOLD,
        }

    def classify(self, text: str) -> dict:
        """Classify a document using the topic classification chain."""

        return self.topic_classification_chain.invoke(text)

    def classify_relevance(self, query: str, document: str) -> dict:
        """Classify document relevance using the relevance chain."""

        return self.relevance_classification_chain.invoke({
            "query": query,
            "document": document,
        })
