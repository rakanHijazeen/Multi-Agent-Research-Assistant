
"""Evaluate topic classification on the real Knowledge Base papers."""

import csv
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from agents.classification.classifier import ClassificationAgent
from agents.document_processing.loaders import DocumentLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_BASE = PROJECT_ROOT / "knowledge_base"
OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"

TOPIC_LABELS = [
    "SOLAR_ENERGY",
    "ELECTRIC_VEHICLES",
    "WATER_POLLUTION",
    "AI_IN_EDUCATION",
    "CYBERSECURITY",
]

FOLDER_LABELS = {
    "solar_energy": "SOLAR_ENERGY",
    "electric_vehicles": "ELECTRIC_VEHICLES",
    "water_pollution": "WATER_POLLUTION",
    "ai_in_education": "AI_IN_EDUCATION",
    "cybersecurity": "CYBERSECURITY",
}


def evaluate_classification():
    """Evaluate the classifier using the real research papers."""

    agent = ClassificationAgent()
    loader = DocumentLoader()

    pdf_files = sorted(KNOWLEDGE_BASE.rglob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError("No PDF papers found in Knowledge Base.")

    y_true = []
    y_pred = []
    records = []

    print("\nREAL RESEARCH PAPER CLASSIFICATION EVALUATION")
    print("=" * 65)

    for index, file_path in enumerate(pdf_files, start=1):

        folder_name = file_path.parent.name.lower()

        if folder_name not in FOLDER_LABELS:
            print(f"Skipping unknown folder: {folder_name}")
            continue

        expected_label = FOLDER_LABELS[folder_name]

        print(f"\n[{index}/{len(pdf_files)}] {file_path.name}")

        documents = loader.load(str(file_path))

        full_text = "\n".join(
            document.page_content for document in documents
        )

        if not full_text.strip():
            print("Skipped: no readable text.")
            continue

        result = agent.classify(full_text)
        predicted_label = result["label"]

        y_true.append(expected_label)
        y_pred.append(predicted_label)

        correct = expected_label == predicted_label

        records.append({
            "file": file_path.name,
            "expected_label": expected_label,
            "predicted_label": predicted_label,
            "correct": correct,
            "confidence": result["confidence"],
        })

        print("Expected:", expected_label)
        print("Predicted:", predicted_label)
        print("Confidence:", round(result["confidence"], 4))
        print("Result:", "CORRECT" if correct else "INCORRECT")

    if not y_true:
        raise ValueError("No papers were successfully evaluated.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    accuracy = accuracy_score(y_true, y_pred)

    labels_with_other = TOPIC_LABELS + ["OTHER"]

    report = classification_report(
        y_true,
        y_pred,
        labels=labels_with_other,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels_with_other,
    )

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print("Total evaluated papers:", len(y_true))
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(matrix)
    print("\nLabel order:", labels_with_other)

    csv_path = OUTPUT_DIR / "classification_predictions.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "file",
                "expected_label",
                "predicted_label",
                "correct",
                "confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(records)

    report_path = OUTPUT_DIR / "classification_report.txt"

    with report_path.open("w", encoding="utf-8") as file:
        file.write("REAL RESEARCH PAPER CLASSIFICATION EVALUATION\n")
        file.write(f"Total evaluated papers: {len(y_true)}\n")
        file.write(f"Accuracy: {accuracy:.4f}\n\n")
        file.write("Classification Report:\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(str(matrix))
        file.write("\nLabel order:\n")
        file.write(", ".join(labels_with_other))

    print("\nResults saved:")
    print(csv_path)
    print(report_path)


if __name__ == "__main__":
    evaluate_classification()
