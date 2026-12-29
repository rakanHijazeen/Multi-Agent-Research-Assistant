"""Mock data matching Role A's real ResearchPipeline output shape.

Use this to develop and test the Analyzer / Writer / Critic / Illustration
agents in isolation, before Role A's and Role B's live outputs are wired in.
Once the real pipeline is ready, only the data source changes — the agents
below read the same field names either way.
"""

from orchestration.state import GraphState


def mock_state_solar_energy() -> GraphState:
    # citation_year is always `int` or `None` here, per the agreed schema —
    # never a string — so Writer/Critic code can rely on that type.
    return {
        "query": "How does solar energy generate electricity, and what are its "
                  "main advantages and disadvantages?",
        "research_topic": "SOLAR_ENERGY",
        "classification": {
            "label": "SOLAR_ENERGY",
            "confidence": 0.82,
            "scores": {
                "SOLAR_ENERGY": 0.82,
                "ELECTRIC_VEHICLES": 0.11,
                "WATER_POLLUTION": 0.02,
                "AI_IN_EDUCATION": 0.01,
                "CYBERSECURITY": 0.01,
            },
        },
        "entities": [
            {"text": "photovoltaic cells", "type": "TECHNOLOGY", "start": 12,
             "end": 31, "score": None, "method": "dictionary", "canonical_id": ""},
            {"text": "2023", "type": "DATE", "start": 55, "end": 59,
             "score": None, "method": "rule", "canonical_id": ""},
        ],
        "retrieved_documents": [
            {
                "source": "knowledge_base/solar_energy/solar_energy_paper_01.pdf",
                "document_id": "doc-se-001",
                "chunk_id": "doc-se-001-c0",
                "chunk_index": 0,
                "content": (
                    "Photovoltaic solar panels convert sunlight directly into "
                    "electrical energy through the photovoltaic effect, in which "
                    "photons striking a semiconductor material excite electrons."
                ),
                "retrieval_rank": 1,
                "retrieval_distance": 0.18,
                "retrieval_score_type": "chroma_distance",
                "citation": "Ahmed, R. (2023). Advances in Photovoltaic Technology. DOI: 10.1234/se01",
                "citation_title": "Advances in Photovoltaic Technology",
                "citation_authors": "Ahmed, R.",
                "citation_year": 2023,
                "citation_doi": "10.1234/se01",
                "citation_url": None,
                "page": 2,
                "start_char": 0,
                "end_char": 180,
                # Per-chunk classification (new, alongside the document-level
                # "classification" above) — same shape, scored per chunk.
                "classification": {
                    "label": "SOLAR_ENERGY",
                    "confidence": 0.88,
                    "scores": {
                        "SOLAR_ENERGY": 0.88,
                        "ELECTRIC_VEHICLES": 0.05,
                        "WATER_POLLUTION": 0.03,
                        "AI_IN_EDUCATION": 0.02,
                        "CYBERSECURITY": 0.02,
                    },
                },
                "relevance": {"label": "relevant", "score": -2.4, "threshold": -10.0},
            },
            {
                "source": "knowledge_base/solar_energy/solar_energy_paper_02.pdf",
                "document_id": "doc-se-002",
                "chunk_id": "doc-se-002-c1",
                "chunk_index": 1,
                "content": (
                    "A key disadvantage of solar energy is its intermittency: "
                    "generation depends on daylight and weather, which requires "
                    "battery storage or grid backup to ensure a stable supply."
                ),
                "retrieval_rank": 2,
                "retrieval_distance": 0.25,
                "retrieval_score_type": "chroma_distance",
                "citation": "Nasser, L. (2022). Grid Integration of Solar Power. DOI: 10.1234/se02",
                "citation_title": "Grid Integration of Solar Power",
                "citation_authors": "Nasser, L.",
                "citation_year": 2022,
                "citation_doi": "10.1234/se02",
                "citation_url": None,
                "page": 5,
                "start_char": 400,
                "end_char": 580,
                "classification": {
                    "label": "SOLAR_ENERGY",
                    "confidence": 0.79,
                    "scores": {
                        "SOLAR_ENERGY": 0.79,
                        "ELECTRIC_VEHICLES": 0.10,
                        "WATER_POLLUTION": 0.05,
                        "AI_IN_EDUCATION": 0.03,
                        "CYBERSECURITY": 0.03,
                    },
                },
                "relevance": {"label": "relevant", "score": -3.1, "threshold": -10.0},
            },
        ],
        "revision_count": 0,
        "figures": [],
    }
