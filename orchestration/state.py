"""Shared state for the whole pipeline (Roles A, B, C, D).

Field names follow Role C's GraphState, since Role C's agents and tests
already use them. Role B's research and browser fields are added.
Team decision needed: agree on this file before anyone else changes it.
"""

from typing import Dict, List, Literal, Optional, TypedDict


class Classification(TypedDict):
    label: str                     # SOLAR_ENERGY, ELECTRIC_VEHICLES, WATER_POLLUTION, AI_IN_EDUCATION, CYBERSECURITY or OTHER
    confidence: float
    scores: Dict[str, float]


class Relevance(TypedDict):
    label: str                     # "relevant", "irrelevant", or "" when no query was given
    score: Optional[float]         # None when no query was given
    threshold: Optional[float]


class RetrievedDocument(TypedDict, total=False):
    source: str
    document_id: Optional[str]
    chunk_id: Optional[str]
    chunk_index: Optional[int]
    content: str                   # the chunk text, needed by Writer and Critic
    retrieval_rank: Optional[int]
    retrieval_distance: Optional[float]
    retrieval_score_type: Optional[str]
    citation: Optional[str]
    citation_title: Optional[str]
    citation_authors: Optional[str]
    citation_year: Optional[int]   # int, from publication_year
    citation_doi: Optional[str]
    citation_url: Optional[str]
    page: Optional[int]
    start_char: Optional[int]
    end_char: Optional[int]
    classification: Classification  # per-chunk topic
    relevance: Relevance


class Entity(TypedDict, total=False):
    text: str
    type: str                      # PERSON, ORGANIZATION, LOCATION, DATE or TECHNOLOGY
    start: int                     # page-relative offset (chunk start + offset within chunk)
    end: int                       # page-relative offset
    score: Optional[float]
    method: str                    # "transformer", "rule" or "dictionary"; "stub" for test data
    document_id: Optional[str]
    chunk_id: Optional[str]
    canonical_id: str              # empty until the entity registry assigns one


class Figure(TypedDict, total=False):
    image_url: str                 # Role C's name (was "path")
    caption: str
    section: str
    prompt: str


class ReactStep(TypedDict):
    thought: str
    action: str                    # tool name, or "finish"
    action_input: str
    observation: str


class GraphState(TypedDict, total=False):
    # --- Inputs ---
    query: str                     # the research question; empty if none was given
    research_topic: str            # the run's main topic label
    classification: Classification
    entities: List[Entity]
    retrieved_documents: List[RetrievedDocument]

    # --- Role B: research ---
    plan: List[str]
    react_steps: List[ReactStep]

    # --- Role C: Analyzer and Writer ---
    outline: str                   # markdown
    draft: str
    citations: List[str]

    # --- Role C: Critic and revision loop (Writer owns revision_count) ---
    critic_scores: Dict[str, int]  # relevance, citation_accuracy, completeness, writing_quality (0-100)
    critic_feedback: str
    critic_verdict: Literal["APPROVE", "REVISE", ""]
    revision_count: int

    # --- Role C: Illustration and final report ---
    figures: List[Figure]
    final_report: str

    # --- Role B: browser ---
    browser_results: List[dict]

    # --- Run info ---
    metrics: dict
    status: str