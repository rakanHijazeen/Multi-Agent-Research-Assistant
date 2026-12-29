"""Shared helpers for working with Role A's retrieved_documents."""


def format_sources_with_content(retrieved_documents: list) -> str:
    """Numbered source list with title + content excerpt.

    Shared by the Writer (to draft from) and the Critic (to check whether
    a cited claim is actually supported by that source's content, not
    just whether the citation number happens to exist).
    """
    lines = []
    for i, doc in enumerate(retrieved_documents, start=1):
        title = doc.get("citation_title") or doc.get("source", "Untitled")
        content = (doc.get("content") or "")[:400]
        lines.append(f"[{i}] {title}: {content}")
    return "\n".join(lines)


def filter_relevant(retrieved_documents: list) -> list:
    """Keep only documents Role A's Classification Agent marked 'relevant'.

    Role A's ResearchPipeline returns every retrieved chunk together with a
    relevance verdict (relevant/irrelevant) — it does not filter them out
    itself. Analyzer, Writer and Critic must not build on, cite, or verify
    against a source that was marked irrelevant — or one that was never
    classified at all. Per the sync agreed with Role B (Aya): a missing
    `relevance`, an empty `relevance`, or a missing `label` are all
    excluded, same as an explicit "irrelevant" — nothing defaults to
    "relevant".
    """
    return [
        doc for doc in retrieved_documents
        if (doc.get("relevance") or {}).get("label") == "relevant"
    ]
