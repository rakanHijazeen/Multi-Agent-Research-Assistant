
"""Converts Role A outputs into the unified orchestration state."""

from typing import Optional


def to_classification(topic_result):
    """Convert ClassificationAgent output into Classification."""
    return {
        "label": topic_result["label"],
        "confidence": float(topic_result["confidence"]),
        "scores": dict(topic_result["scores"]),
    }


def compute_run_classification(retrieved_documents):
    """Calculate the main topic from retrieved chunks."""

    relevant = [
        doc for doc in retrieved_documents
        if doc.get("relevance", {}).get("label") == "relevant"
    ]

    pool = relevant or retrieved_documents

    if not pool:
        return None

    groups = {}

    for doc in pool:
        classification = doc["classification"]
        label = classification["label"]
        groups.setdefault(label, []).append(classification)

    label, items = max(
        groups.items(),
        key=lambda item: (
            len(item[1]),
            sum(x["confidence"] for x in item[1]) / len(item[1]),
        ),
    )

    return {
        "label": label,
        "confidence": (
            sum(item["confidence"] for item in items) / len(items)
        ),
        "scores": dict(items[0]["scores"]),
    }


def to_relevance(relevance_result: Optional[dict]):
    """Convert relevance output into the shared Relevance structure."""

    if relevance_result is None:
        return {
            "label": "",
            "score": None,
            "threshold": None,
        }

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
    """Convert one ChromaDB search result into RetrievedDocument."""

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
    """Convert NER outputs into shared Entity records."""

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
