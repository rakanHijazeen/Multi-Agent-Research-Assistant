
"""Shared state for the whole pipeline (Roles A, B, C, D).

Field names follow Role C's GraphState, since Role C's agents and tests
already use them. Role B's research and browser fields are added.
Team decision needed: agree on this file before anyone else changes it.
"""

from typing import Dict, List, Literal, Optional, TypedDict


class Classification(TypedDict):
    label: str
    confidence: float
    scores: Dict[str, float]


class Relevance(TypedDict):
    label: str
    score: Optional[float]
    threshold: Optional[float]


class RetrievedDocument(TypedDict, total=False):
    source: str
    document_id: Optional[str]
    chunk_id: Optional[str]
    chunk_index: Optional[int]
    content: str
    retrieval_rank: Optional[int]
    retrieval_distance: Optional[float]
    retrieval_score_type: Optional[str]
    citation: Optional[str]
    citation_title: Optional[str]
    citation_authors: Optional[str]
    citation_year: Optional[int]
    citation_doi: Optional[str]
    citation_url: Optional[str]
    page: Optional[int]
    start_char: Optional[int]
    end_char: Optional[int]
    classification: Classification
    relevance: Relevance


class Entity(TypedDict, total=False):
    text: str
    type: str
    start: int
    end: int
    score: Optional[float]
    method: str
    document_id: Optional[str]
    chunk_id: Optional[str]
    canonical_id: str


class Figure(TypedDict, total=False):
    image_url: str
    caption: str
    section: str
    prompt: str


class ReactStep(TypedDict):
    thought: str
    action: str
    action_input: str
    observation: str


class GraphState(TypedDict, total=False):
    # Inputs
    query: str
    research_topic: str
    classification: Classification
    entities: List[Entity]
    retrieved_documents: List[RetrievedDocument]

    # Role B: research
    plan: List[str]
    react_steps: List[ReactStep]

    # Role C: Analyzer and Writer
    outline: str
    draft: str
    citations: List[str]

    # Role C: Critic and revision loop
    critic_scores: Dict[str, int]
    critic_feedback: str
    critic_verdict: Literal["APPROVE", "REVISE", ""]
    revision_count: int

    # Role C: Illustration and final report
    figures: List[Figure]
    final_report: str

    # Role B: browser
    browser_results: List[dict]

    # Run info
    metrics: dict
    status: str
