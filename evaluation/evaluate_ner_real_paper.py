
"""Evaluate the NER agent on real research paper excerpts."""

import json
from pathlib import Path

from agents.ner.ner_agent import NERAgent


TEST_DATA = [
    {
        "text": (
            "Edwards School of Business, University of Saskatchewan, "
            "25 Campus Drive, Saskatoon, SK, S7N 5A7, Canada"
        ),
        "expected": [
            ("Edwards School of Business", "ORGANIZATION"),
            ("University of Saskatchewan", "ORGANIZATION"),
            ("Campus Drive", "LOCATION"),
            ("Saskatoon", "LOCATION"),
            ("SK", "LOCATION"),
            ("Canada", "LOCATION"),
        ],
    },
    {
        "text": (
            "Lazaridis School of Business & Economics, Wilfrid Laurier "
            "University, Ontario, N2L 3C5, Canada"
        ),
        "expected": [
            ("Lazaridis School of Business & Economics", "ORGANIZATION"),
            ("Wilfrid Laurier University", "ORGANIZATION"),
            ("Ontario", "LOCATION"),
            ("Canada", "LOCATION"),
        ],
    },
    {
        "text": (
            "Khan Academy offers Khanmigo, an AI tutor harnessing "
            "GPT-4 capabilities, delivering personalized learning support."
        ),
        "expected": [
            ("Khan Academy", "ORGANIZATION"),
            ("GPT-4", "TECHNOLOGY"),
        ],
    },
    {
        "text": (
            "Similarly, Duolingo, a language learning platform, uses "
            "sophisticated AI systems to improve learner experiences."
        ),
        "expected": [
            ("Duolingo", "ORGANIZATION"),
        ],
    },
    {
        "text": (
            "Received 15 January 2024; Received in revised form "
            "14 April 2024; Accepted 4 May 2024; Available online 9 May 2024."
        ),
        "expected": [
            ("15 January 2024", "DATE"),
            ("14 April 2024", "DATE"),
            ("4 May 2024", "DATE"),
            ("9 May 2024", "DATE"),
        ],
    },
    {
        "text": (
            "Typical examples of AI technologies include expert systems, "
            "neural networks (including machine learning and deep learning "
            "techniques), fuzzy logic, genetic algorithms, and intelligent agents."
        ),
        "expected": [
            ("neural networks", "TECHNOLOGY"),
            ("machine learning", "TECHNOLOGY"),
            ("deep learning", "TECHNOLOGY"),
        ],
    },
    {
        "text": (
            "Shan Wang, Fang Wang, Zhen Zhu, Jingxuan Wang, "
            "Tam Tran, Zhao Du"
        ),
        "expected": [
            ("Shan Wang", "PERSON"),
            ("Fang Wang", "PERSON"),
            ("Zhen Zhu", "PERSON"),
            ("Jingxuan Wang", "PERSON"),
            ("Tam Tran", "PERSON"),
            ("Zhao Du", "PERSON"),
        ],
    },
]


def calculate_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
    }


def evaluate_real_paper():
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

    detailed_results = []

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

        missing = expected - predicted
        extra = predicted - expected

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

        detailed_results.append({
            "sample": index,
            "text": sample["text"],
            "expected": [
                {"text": text, "type": entity_type}
                for text, entity_type in sample["expected"]
            ],
            "predicted": [
                {
                    "text": entity["text"],
                    "type": entity["type"],
                    "method": entity["method"],
                }
                for entity in predictions
            ],
            "missing": [
                {"text": text, "type": entity_type}
                for text, entity_type in sorted(missing)
            ],
            "extra": [
                {"text": text, "type": entity_type}
                for text, entity_type in sorted(extra)
            ],
        })

    total_tp = sum(item["tp"] for item in counts.values())
    total_fp = sum(item["fp"] for item in counts.values())
    total_fn = sum(item["fn"] for item in counts.values())

    metrics = {
        entity_type: calculate_metrics(
            values["tp"], values["fp"], values["fn"]
        )
        for entity_type, values in counts.items()
    }

    metrics["MICRO_AVERAGE"] = calculate_metrics(
        total_tp, total_fp, total_fn
    )

    results = {
        "dataset": "Real research paper excerpts",
        "paper": (
            "Artificial intelligence in education: "
            "A systematic literature review"
        ),
        "number_of_samples": len(TEST_DATA),
        "entity_counts": counts,
        "metrics": metrics,
        "total": {
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn,
        },
        "detailed_results": detailed_results,
    }

    output_dir = Path("evaluation/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "ner_real_paper_results.json"
    report_path = output_dir / "ner_real_paper_report.txt"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    with report_path.open("w", encoding="utf-8") as file:
        file.write("NER REAL PAPER EVALUATION\n")
        file.write("=" * 60 + "\n")
        file.write(f"Test samples: {len(TEST_DATA)}\n\n")

        for entity_type, values in metrics.items():
            file.write(
                f"{entity_type}: "
                f"Precision={values['precision']}, "
                f"Recall={values['recall']}, "
                f"F1={values['f1_score']}\n"
            )

        file.write("\nTOTAL COUNTS\n")
        file.write(f"TP: {total_tp}\n")
        file.write(f"FP: {total_fp}\n")
        file.write(f"FN: {total_fn}\n")

        file.write("\nDETAILED ERRORS\n")

        for item in detailed_results:
            file.write(f"\nSample {item['sample']}\n")
            file.write(f"Missing: {item['missing']}\n")
            file.write(f"Extra: {item['extra']}\n")

    print("\nNER REAL PAPER EVALUATION")
    print("=" * 60)

    for entity_type, values in metrics.items():
        print(
            f"{entity_type:<18}"
            f"Precision: {values['precision']:.4f}  "
            f"Recall: {values['recall']:.4f}  "
            f"F1: {values['f1_score']:.4f}"
        )

    print("\nTotal TP:", total_tp)
    print("Total FP:", total_fp)
    print("Total FN:", total_fn)

    print("\nResults saved:")
    print(json_path)
    print(report_path)


if __name__ == "__main__":
    evaluate_real_paper()
