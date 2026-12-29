"""Stub nodes for classification, NER and browser.

Classification and NER return results in the unified shape, using the adapter.
Replace the stub models with the real ClassificationAgent and NERAgent
(Role A) when they're wired in.
"""

from orchestration.adapter import (
    compute_run_classification,
    to_classification,
    to_entities,
    to_relevance,
)


def _stub_topic(content):
    return {"label": "SOLAR_ENERGY", "confidence": 0.69,
            "scores": {"SOLAR_ENERGY": 0.69, "ELECTRIC_VEHICLES": 0.0, "WATER_POLLUTION": 0.0,
                       "AI_IN_EDUCATION": 0.0, "CYBERSECURITY": 0.0}}


def _stub_relevance(query, content):
    return {"label": "relevant", "score": 3.85, "threshold": -10.0}


def classification_node(state):
    query = state.get("query", "")
    documents = []
    for doc in state.get("retrieved_documents") or []:
        topic = _stub_topic(doc["content"])
        relevance = _stub_relevance(query, doc["content"]) if query else None
        updated = dict(doc)
        updated["classification"] = to_classification(topic)
        updated["relevance"] = to_relevance(relevance)
        documents.append(updated)
    run = compute_run_classification(documents)
    return {
        "retrieved_documents": documents,
        "classification": run,
        "research_topic": run["label"] if run else "",
    }


def _stub_ner(content):
    if "solar" in content.lower():
        return [{"text": "Solar energy", "type": "TECHNOLOGY", "start": 0, "end": 12,
                 "score": None, "method": "dictionary"}]
    return []


def ner_node(state):
    entities = []
    for doc in state.get("retrieved_documents") or []:
        entities += to_entities(_stub_ner(doc["content"]), doc["document_id"], doc["chunk_id"])
    return {"entities": entities}


def browser_stub(state):
    return {"browser_results": []}