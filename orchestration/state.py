from typing import Literal, TypedDict


class SourceRecord(TypedDict):
    document_id: str       # from Role A's chunk metadata
    chunk_ids: list[str]   # chunks used from this document
    title: str
    url: str               # empty if unknown
    doi: str               # empty if unknown
    published: str         # publication year as a string, e.g. "2025" (from Role A's publication_year); empty if unknown
    retrieval_rank: int    # position in search results
    retrieval_distance: float


class Classification(TypedDict):
    document_id: str
    chunk_id: str
    topic: str             # SOLAR_ENERGY, ELECTRIC_VEHICLES, WATER_POLLUTION, AI_IN_EDUCATION, CYBERSECURITY or OTHER
    topic_confidence: float  # Role A's "confidence"
    doc_type: str          # OPTIONAL: not required by the course (doctor's answer); empty string if not classified
    relevance: str         # "relevant" or "irrelevant" (Role A's "label")
    relevance_score: float  # Role A's "score" (cross-encoder logit)


class EntityMention(TypedDict):
    document_id: str
    chunk_id: str
    text: str
    type: str              # PERSON, ORGANIZATION, LOCATION, DATE or TECHNOLOGY
    start: int
    end: int
    method: str            # "transformer" (BERT), "rule" (dates, Role A's name), "dictionary" (technology terms); "stub" for test data
    score: float | None
    canonical_id: str      # empty until the entity registry assigns one


class ReactStep(TypedDict):
    thought: str
    action: str            # tool name, or "finish"
    action_input: str
    observation: str


class Section(TypedDict):
    heading: str
    claims: list[str]
    source_ids: list[str]


class Figure(TypedDict):
    path: str
    caption: str
    section: str


class RunMetrics(TypedDict):
    node_seconds: dict[str, float]
    llm_tokens: int
    llm_cost_usd: float
    react_steps: int
    model_type: str        # "MoE" or "dense"


class ResearchState(TypedDict, total=False):
    question: str
    plan: list[str]
    sources: list[SourceRecord]
    classifications: list[Classification]
    entities: list[EntityMention]
    react_steps: list[ReactStep]
    browser_results: list[dict]
    outline: list[Section]
    draft: str
    critic_verdict: Literal["APPROVE", "REVISE", ""]
    critic_notes: str
    critic_scores: dict[str, float]
    revision_count: int
    figures: list[Figure]
    metrics: RunMetrics
    status: str