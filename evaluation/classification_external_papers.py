
"""Evaluate classification on two external research papers."""

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import accuracy_score

from agents.classification.classifier import ClassificationAgent
from agents.document_processing.loaders import DocumentLoader


EXTERNAL_DIR = PROJECT_ROOT / "evaluation" / "external_documents"
OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"

EXTERNAL_PAPERS = [
    {
        "file": "healthcare_paper.pdf",
        "expected_label": "OTHER",
        "topic": "Healthcare and Medicine",
    },
    {
        "file": "psychology_paper.pdf",
        "expected_label": "OTHER",
        "topic": "Psychology",
    },
]


def evaluate_external_papers():
    """Evaluate the classifier on external research papers."""

    agent = ClassificationAgent()
    loader = DocumentLoader()

    y_true = []
    y_pred = []
    records = []

    print("\nEXTERNAL RESEARCH PAPERS CLASSIFICATION")
    print("=" * 65)

    for index, paper in enumerate(EXTERNAL_PAPERS, start=1):
        file_path = EXTERNAL_DIR / paper["file"]

        if not file_path.exists():
            raise FileNotFoundError(
                f"Paper not found: {file_path}"
            )

        documents = loader.load(str(file_path))

        full_text = "\n".join(
            document.page_content for document in documents
        )

        if not full_text.strip():
            raise ValueError(
                f"No readable text extracted from {paper['file']}"
            )

        result = agent.classify(full_text)

        expected = paper["expected_label"]
        predicted = result["label"]
        correct = expected == predicted

        y_true.append(expected)
        y_pred.append(predicted)

        records.append({
            "file": paper["file"],
            "topic": paper["topic"],
            "pages": len(documents),
            "expected_label": expected,
            "predicted_label": predicted,
            "correct": correct,
            "confidence": result["confidence"],
        })

        print(f"\n[{index}/{len(EXTERNAL_PAPERS)}] {paper['file']}")
        print("Topic:", paper["topic"])
        print("Pages:", len(documents))
        print("Expected:", expected)
        print("Predicted:", predicted)
        print("Best similarity:", round(result["confidence"], 4))
        print("Result:", "CORRECT" if correct else "INCORRECT")

    accuracy = accuracy_score(y_true, y_pred)

    other_correct = sum(
        prediction == "OTHER" for prediction in y_pred
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save individual predictions.
    csv_path = OUTPUT_DIR / "classification_external_papers.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "file",
                "topic",
                "pages",
                "expected_label",
                "predicted_label",
                "correct",
                "confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(records)

    # Save evaluation report.
    report_path = OUTPUT_DIR / "classification_external_papers_report.txt"

    with report_path.open("w", encoding="utf-8") as file:
        file.write("EXTERNAL RESEARCH PAPERS CLASSIFICATION EVALUATION\n")
        file.write("=" * 60 + "\n\n")
        file.write(f"Total papers: {len(y_true)}\n")
        file.write(f"Correct predictions: {other_correct}\n")
        file.write(f"OTHER recall: {accuracy:.4f}\n")
        file.write(f"Accuracy: {accuracy:.4f}\n\n")

        for record in records:
            file.write(f"File: {record['file']}\n")
            file.write(f"Topic: {record['topic']}\n")
            file.write(f"Pages: {record['pages']}\n")
            file.write(
                f"Expected: {record['expected_label']}\n"
            )
            file.write(
                f"Predicted: {record['predicted_label']}\n"
            )
            file.write(
                f"Confidence: {record['confidence']:.4f}\n"
            )
            file.write(
                f"Correct: {record['correct']}\n\n"
            )

        file.write(
            "Note: This is a pilot evaluation using two external "
            "research papers. Both papers are expected to be OTHER. "
            "The results should not be interpreted as a general "
            "classification benchmark."
        )

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)
    print("Total papers:", len(y_true))
    print("Correct predictions:", other_correct)
    print(f"OTHER recall: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nResults saved:")
    print(csv_path)
    print(report_path)


if __name__ == "__main__":
    evaluate_external_papers()
