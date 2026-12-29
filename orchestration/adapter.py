"""Converts Role A's outputs into the unified state (orchestration/state.py).

Role A's functions return plain dicts with their own key names. These
functions rename keys, attach chunk text, and nest relevance inside each
retrieved document, which is the shape Role C's agents read.
"""

from typing import Optional


def to_classification(topic_result):
    """ClassificationAgent.classify() output -> per-chunk Classification."""
    return {
        "label": topic_result["label"],
        "confidence": float(topic_result["confidence"]),
        "scores": dict(topic_result["scores"]),
    }


def compute_run_classification(retrieved_documents):
    """Run-level topic from the relevant chunks.

    Most common label wins; ties go to the higher mean confidence.
    If no chunk is marked relevant (or none has a relevance label because no
    query was given), all chunks are used. Returns None when there are no chunks.
    """
    relevant = [d for d in retrieved_documents
                if d["relevance"]["label"] == "relevant"]
    pool = relevant or retrieved_documents
    if not pool:
        return None

    groups = {}
    for doc in pool:
        groups.setdefault(doc["classification"]["label"], []).append(doc["classification"])

    label, items = max(
        groups.items(),
        key=lambda kv: (len(kv[1]), sum(c["confidence"] for c in kv[1]) / len(kv[1])),
    )
    first_scores = items[0]["scores"]
    return {
        "label": label,
        "confidence": sum(c["confidence"] for c in items) / len(items),
        "scores": dict(first_scores),
    }


def to_relevance(relevance_result: Optional[dict]):
    """ClassificationAgent.classify_relevance() output -> relevance.

    With no research query, relevance cannot be computed, so the fields stay
    empty. Consumers must treat "" as not relevant.
    """
    if relevance_result is None:
        return {"label": "", "score": None, "threshold": None}
    return {
        "label": relevance_result["label"],
        "score": float(relevance_result["score"]),
        "threshold": float(relevance_result["threshold"]),
    }


def to_retrieved_document(hit_metadata, content, rank, distance, topic_result, relevance_result=None):
    """One ResearchVectorStore.search() hit -> one RetrievedDocument.

    hit_metadata: the chunk's metadata dict. Missing values become None.
    topic_result: ClassificationAgent.classify() output for this chunk.
    """
    year = hit_metadata.get("publication_year")
    title = hit_metadata.get("title")
    doi = hit_metadata.get("doi")
    url = hit_metadata.get("url")
    return {
        "source": hit_metadata.get("source", ""),
        "document_id": hit_metadata.get("document_id"),
        "chunk_id": hit_metadata.get("chunk_id"),
        "chunk_index": hit_metadata.get("chunk_index"),
        "content": content,
        "retrieval_rank": int(rank),
        "retrieval_distance": float(distance),
        "retrieval_score_type": "chroma_distance",
        "citation": _citation_text(title, year, doi),
        "citation_title": title,
        "citation_authors": hit_metadata.get("authors"),
        "citation_year": int(year) if year is not None else None,
        "citation_doi": doi,
        "citation_url": url,
        "page": hit_metadata.get("page"),
        "start_char": hit_metadata.get("start_char"),
        "end_char": hit_metadata.get("end_char"),
        "classification": to_classification(topic_result),
        "relevance": to_relevance(relevance_result),
    }


def to_entities(ner_results, document_id, chunk_id):
    """NERAgent.extract() output -> Entity records. canonical_id is set later by the registry."""
    return [
        {
            "text": item["text"],
            "type": item["type"],
            "start": int(item["start"]),
            "end": int(item["end"]),
            "score": item["score"],
            "method": item["method"],
            "document_id": document_id,
            "chunk_id": chunk_id,
            "canonical_id": "",
        }
        for item in ner_results
    ]


def _citation_text(title, year, doi):
    parts = []
    if title:
        parts.append(title)
    if year is not None:
        parts.append(f"({year})")
    if doi:
        parts.append(f"DOI: {doi}")
    return ". ".join(parts) if parts else None