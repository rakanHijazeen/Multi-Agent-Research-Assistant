
"""Expanded NER evaluation with detailed error analysis."""

from agents.ner.ner_agent import NERAgent


TEST_DATA = [
    {
        "text": "Albert Einstein was born in Germany in 1879.",
        "expected": [
            ("Albert Einstein", "PERSON"),
            ("Germany", "LOCATION"),
            ("1879", "DATE"),
        ],
    },
    {
        "text": "Barack Obama visited Paris in 2015.",
        "expected": [
            ("Barack Obama", "PERSON"),
            ("Paris", "LOCATION"),
            ("2015", "DATE"),
        ],
    },
    {
        "text": "Marie Curie conducted scientific research in France.",
        "expected": [
            ("Marie Curie", "PERSON"),
            ("France", "LOCATION"),
        ],
    },
    {
        "text": "Google developed artificial intelligence technologies.",
        "expected": [
            ("Google", "ORGANIZATION"),
            ("artificial intelligence", "TECHNOLOGY"),
        ],
    },
    {
        "text": "Microsoft uses machine learning in its products.",
        "expected": [
            ("Microsoft", "ORGANIZATION"),
            ("machine learning", "TECHNOLOGY"),
        ],
    },
    {
        "text": "Solar panels generate electricity using photovoltaic cells.",
        "expected": [
            ("Solar panels", "TECHNOLOGY"),
            ("photovoltaic cells", "TECHNOLOGY"),
        ],
    },
    {
        "text": "The research was conducted in Jordan in 2024.",
        "expected": [
            ("Jordan", "LOCATION"),
            ("2024", "DATE"),
        ],
    },
    {
        "text": "Microsoft uses machine learning and cloud computing.",
        "expected": [
            ("Microsoft", "ORGANIZATION"),
            ("machine learning", "TECHNOLOGY"),
            ("cloud computing", "TECHNOLOGY"),
        ],
    },
    {
        "text": "John Smith works at Google in London.",
        "expected": [
            ("John Smith", "PERSON"),
            ("Google", "ORGANIZATION"),
            ("London", "LOCATION"),
        ],
    },
    {
        "text": "NASA researches space technology in the United States.",
        "expected": [
            ("NASA", "ORGANIZATION"),
            ("United States", "LOCATION"),
            ("technology", "TECHNOLOGY"),
        ],
    },
    {
        "text": "Apple uses encryption to protect user data.",
        "expected": [
            ("Apple", "ORGANIZATION"),
            ("encryption", "TECHNOLOGY"),
        ],
    },
    {
        "text": "Electric vehicles use lithium-ion batteries.",
        "expected": [
            ("Electric vehicles", "TECHNOLOGY"),
            ("lithium-ion batteries", "TECHNOLOGY"),
        ],
    },
    {
        "text": "The conference took place in Japan in 2023.",
        "expected": [
            ("Japan", "LOCATION"),
            ("2023", "DATE"),
        ],
    },
    {
        "text": "The study was published on March 15, 2022.",
        "expected": [
            ("March 15, 2022", "DATE"),
        ],
    },
    {
        "text": "Phishing attacks can expose personal information.",
        "expected": [
            ("Phishing", "TECHNOLOGY"),
        ],
    },
    {
        "text": "Sarah Johnson presented her research at the university.",
        "expected": [
            ("Sarah Johnson", "PERSON"),
        ],
    },
    {
        "text": "The World Health Organization published a report in 2021.",
        "expected": [
            ("World Health Organization", "ORGANIZATION"),
            ("2021", "DATE"),
        ],
    },
    {
        "text": "Solar energy can reduce dependence on fossil fuels.",
        "expected": [
            ("Solar energy", "TECHNOLOGY"),
        ],
    },
    {
        "text": "The team visited New York during the summer.",
        "expected": [
            ("New York", "LOCATION"),
        ],
    },
    {
        "text": "Blockchain technology supports secure digital transactions.",
        "expected": [
            ("Blockchain", "TECHNOLOGY"),
        ],
    },
    {
        "text": "Students attended a lecture about history and culture.",
        "expected": [],
    },
    {
        "text": "The experiment examined different teaching methods.",
        "expected": [],
    },
    {
        "text": "Water quality is important for public health.",
        "expected": [],
    },
    {
        "text": "The weather was warm and sunny throughout the day.",
        "expected": [],
    },
    {
        "text": "Researchers studied traditional cooking methods.",
        "expected": [],
    },
]


def evaluate_ner():
    """Evaluate NER and display errors for manual inspection."""

    agent = NERAgent()

    entity_types = [
        "PERSON",
        "ORGANIZATION",
        "LOCATION",
        "DATE",
        "TECHNOLOGY",
    ]

    counts = {
        entity_type: {"tp": 0, "fp": 0, "fn": 0}
        for entity_type in entity_types
    }

    print("\nDETAILED NER PREDICTIONS")
    print("=" * 70)

    for index, sample in enumerate(TEST_DATA, start=1):
        predictions = agent.extract(sample["text"])

        expected = {
            (text.casefold(), entity_type)
            for text, entity_type in sample["expected"]
        }

        predicted = {
            (entity["text"].casefold(), entity["type"])
            for entity in predictions
        }

        print(f"\nSentence {index}: {sample['text']}")
        print("Expected:", sample["expected"])
        print(
            "Predicted:",
            [
                (entity["text"], entity["type"])
                for entity in predictions
            ],
        )

        missing = expected - predicted
        extra = predicted - expected

        if missing:
            print("MISSING:", sorted(missing))

        if extra:
            print("EXTRA:", sorted(extra))

        for entity_type in entity_types:
            expected_type = {
                item for item in expected if item[1] == entity_type
            }

            predicted_type = {
                item for item in predicted if item[1] == entity_type
            }

            counts[entity_type]["tp"] += len(
                expected_type & predicted_type
            )
            counts[entity_type]["fp"] += len(
                predicted_type - expected_type
            )
            counts[entity_type]["fn"] += len(
                expected_type - predicted_type
            )

    print("\n\nEXPANDED NER EVALUATION")
    print("=" * 65)
    print("Total test sentences:", len(TEST_DATA))
    print("-" * 65)
    print(f"{'Entity':<18}{'Precision':<14}{'Recall':<14}{'F1-score':<14}")

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for entity_type in entity_types:
        tp = counts[entity_type]["tp"]
        fp = counts[entity_type]["fp"]
        fn = counts[entity_type]["fn"]

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        print(
            f"{entity_type:<18}"
            f"{precision:<14.3f}"
            f"{recall:<14.3f}"
            f"{f1:<14.3f}"
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

    micro_precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0.0
    )

    micro_recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0.0
    )

    micro_f1 = (
        2 * micro_precision * micro_recall
        / (micro_precision + micro_recall)
        if micro_precision + micro_recall else 0.0
    )

    print("\nOVERALL MICRO METRICS")
    print("Precision:", round(micro_precision, 4))
    print("Recall:", round(micro_recall, 4))
    print("F1-score:", round(micro_f1, 4))

    print("\nTOTAL ENTITY COUNTS")
    print("True Positives:", total_tp)
    print("False Positives:", total_fp)
    print("False Negatives:", total_fn)


if __name__ == "__main__":
    evaluate_ner()
