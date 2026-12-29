"""Converts Role A's outputs into the shared state schema (orchestration/state.py).

Role A's functions return plain dicts with their own key names. The functions
here rename those keys to the schema's names and fill in fields Role A does
not produce. Nothing here imports Role A's code, so this file stays light.
"""

from orchestration.state import Classification, EntityMention, SourceRecord


def to_classification(topic_result, relevance_result, document_id, chunk_id, doc_type=""):
    """Combine ClassificationAgent.classify() and classify_relevance() into one record.

    topic_result:     {"label", "confidence", "scores"}  (from classify)
    relevance_result: {"label", "score", "threshold"}     (from classify_relevance)
    """
    return Classification(
        document_id=document_id,
        chunk_id=chunk_id,
        topic=topic_result["label"],
        topic_confidence=float(topic_result["confidence"]),
        doc_type=doc_type,  # optional; empty unless a doc type classifier exists
        relevance=relevance_result["label"],
        relevance_score=float(relevance_result["score"]),
    )


def to_entities(ner_results, document_id, chunk_id):
    """Convert NERAgent.extract() output to EntityMention records.

    canonical_id is left empty here; the entity registry fills it in later.
    """
    entities = []
    for item in ner_results:
        entities.append(EntityMention(
            document_id=document_id,
            chunk_id=chunk_id,
            text=item["text"],
            type=item["type"],
            start=int(item["start"]),
            end=int(item["end"]),
            method=item["method"],
            score=item["score"],  # float for transformer results, None otherwise
            canonical_id="",
        ))
    return entities


def to_source(metadata, document_id, chunk_ids, retrieval_rank, retrieval_distance):
    """Build a SourceRecord from one search hit's metadata.

    metadata: the chunk's metadata dict from ResearchVectorStore.search().
    Missing values become empty strings, as the schema requires.
    """
    year = metadata.get("publication_year")
    return SourceRecord(
        document_id=document_id,
        chunk_ids=list(chunk_ids),
        title=metadata.get("title", ""),
        url=metadata.get("url", ""),
        doi=metadata.get("doi", ""),
        published=str(year) if year is not None else "",
        retrieval_rank=int(retrieval_rank),
        retrieval_distance=float(retrieval_distance),
    )


if __name__ == "__main__":
    # Made-up example with Role A's key names, to check the conversion.
    topic = {"label": "SOLAR_ENERGY", "confidence": 0.69, "scores": {"SOLAR_ENERGY": 0.69}}
    relevance = {"label": "relevant", "score": 3.85, "threshold": -10.0}
    print(to_classification(topic, relevance, "doc-1", "doc-1-chunk-0"))

    ner = [{"text": "Solar energy", "type": "TECHNOLOGY", "start": 0, "end": 12,
            "score": None, "method": "dictionary"}]
    print(to_entities(ner, "doc-1", "doc-1-chunk-0"))

    meta = {"title": "A Review", "doi": "10.1/x", "url": "https://doi.org/10.1/x", "publication_year": 2025}
    print(to_source(meta, "doc-1", ["doc-1-chunk-0"], 1, 0.42))