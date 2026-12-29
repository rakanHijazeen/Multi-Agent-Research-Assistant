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
    relevant = [
        doc for doc in retrieved_documents
        if (doc.get("relevance") or {}).get("label") == "relevant"
    ]
    pool = relevant or retrieved_documents
    if not pool:
        return None

    groups = {}
    for doc in pool:
        classification = doc["classification"]
        groups.setdefault(classification["label"], []).append(classification)

    label, items = max(
        groups.items(),
        key=lambda item: (
            len(item[1]),
            sum(x["confidence"] for x in item[1]) / len(item[1]),
        ),
    )
    return {
        "label": label,
        "confidence": sum(item["confidence"] for item in items) / len(items),
        "scores": dict(items[0]["scores"]),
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


def to_retrieved_document(
    hit_metadata,
    content,
    rank,
    distance,
    topic_result,
    relevance_result=None,
):
    """One ResearchVectorStore.search() hit -> one RetrievedDocument.

    hit_metadata: the chunk's metadata dict. Missing values become None.
    topic_result: ClassificationAgent.classify() output for this chunk.
    """
    year = hit_metadata.get("publication_year")
    title = hit_metadata.get("title")
    doi = hit_metadata.get("doi")
    url = hit_metadata.get("url")

    authors = (
        hit_metadata.get("citation_authors")
        or hit_metadata.get("authors")
        or hit_metadata.get("author")
    )
    if isinstance(authors, list):
        authors = ", ".join(str(author) for author in authors)

    try:
        citation_year = int(year) if year is not None else None
    except (TypeError, ValueError):
        citation_year = None

    citation_parts = []
    if authors:
        citation_parts.append(str(authors))
    if year is not None:
        citation_parts.append(f"({year})")
    if title:
        citation_parts.append(f"{title}.")
    if doi:
        citation_parts.append(f"DOI: {doi}")
    elif url:
        citation_parts.append(f"URL: {url}")
    citation = " ".join(citation_parts) if citation_parts else None

    return {
        "source": hit_metadata.get("source", ""),
        "document_id": hit_metadata.get("document_id"),
        "chunk_id": hit_metadata.get("chunk_id"),
        "chunk_index": hit_metadata.get("chunk_index"),
        "content": content,
        "retrieval_rank": int(rank),
        "retrieval_distance": float(distance),
        "retrieval_score_type": "chroma_distance",
        "citation": citation,
        "citation_title": title,
        "citation_authors": authors,
        "citation_year": citation_year,
        "citation_doi": doi,
        "citation_url": url,
        "page": hit_metadata.get("page"),
        "start_char": hit_metadata.get("start_char"),
        "end_char": hit_metadata.get("end_char"),
        "classification": to_classification(topic_result),
        "relevance": to_relevance(relevance_result),
    }


def to_entities(ner_results, document_id, chunk_id):
    """NERAgent.extract() output -> Entity records.

    start and end must be page-relative. Role A's pipeline shifts them before
    calling this function, when chunk offsets are known. canonical_id is set later
    by the entity registry.
    """
    return [
        {
            "text": item["text"],
            "type": item["type"],
            "start": int(item["start"]),
            "end": int(item["end"]),
            "score": item.get("score"),
            "method": item["method"],
            "document_id": document_id,
            "chunk_id": chunk_id,
            "canonical_id": "",
        }
        for item in ner_results
    ]