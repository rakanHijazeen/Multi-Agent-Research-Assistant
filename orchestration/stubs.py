from orchestration.llm_config import MAX_REVISIONS

# Set to True to force the Critic to always return REVISE (used to test the loop).
CRITIC_ALWAYS_REVISE = False


def research_stub(state):
    return {
        "plan": ["sub-question 1", "sub-question 2"],
        "sources": [{
            "document_id": "doc-stub-1",
            "chunk_ids": ["chunk-stub-1"],
            "title": "Stub source",
            "url": "",
            "doi": "",
            "published": "",
            "retrieval_rank": 1,
            "retrieval_distance": 0.0,
        }],
        "classifications": [{
            "document_id": "doc-stub-1",
            "chunk_id": "chunk-stub-1",
            "topic": "SOLAR_ENERGY",
            "topic_confidence": 0.9,
            "relevance": "relevant",
            "relevance_score": 0.9,
        }],
        "entities": [{
            "document_id": "doc-stub-1",
            "chunk_id": "chunk-stub-1",
            "text": "Stub Entity",
            "type": "ORGANIZATION",
            "start": 0,
            "end": 11,
            "method": "stub",
            "score": None,
            "canonical_id": "",
        }],
        "react_steps": [{
            "thought": "stub thought",
            "action": "finish",
            "action_input": "",
            "observation": "stub observation",
        }],
    }


def analyzer_stub(state):
    return {"outline": [{"heading": "Stub section", "claims": ["stub claim"], "source_ids": ["doc-stub-1"]}]}


def writer_stub(state):
    return {"draft": f"Stub draft for: {state.get('question', '')}"}


def critic_stub(state):
    revisions = state.get("revision_count", 0)
    if CRITIC_ALWAYS_REVISE and revisions < MAX_REVISIONS:
        verdict = "REVISE"
    else:
        verdict = "APPROVE"
    return {
        "critic_verdict": verdict,
        "critic_notes": "stub notes",
        "critic_scores": {"accuracy": 1.0, "citations": 1.0},
    }


def revise_stub(state):
    # Called before the Writer runs again on REVISE.
    return {"revision_count": state.get("revision_count", 0) + 1}


def illustration_stub(state):
    return {"figures": []}


def browser_stub(state):
    return {"browser_results": []}


def classification_stub(state):
    return {"classifications": [{
        "document_id": "doc-stub-1",
        "chunk_id": "chunk-stub-1",
        "topic": "SOLAR_ENERGY",
        "topic_confidence": 0.9,
        "relevance": "relevant",
        "relevance_score": 0.9,
    }]}


def ner_stub(state):
    return {"entities": [{
        "document_id": "doc-stub-1",
        "chunk_id": "chunk-stub-1",
        "text": "Stub Entity",
        "type": "ORGANIZATION",
        "start": 0,
        "end": 11,
        "method": "stub",
        "score": None,
        "canonical_id": "",
    }]}