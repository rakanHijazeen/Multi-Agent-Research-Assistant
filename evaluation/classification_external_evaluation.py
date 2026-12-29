
"""Evaluate the topic classifier on external out-of-scope examples."""

import csv
import sys
from pathlib import Path

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from agents.classification.classifier import ClassificationAgent


OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"

TOPIC_LABELS = [
    "SOLAR_ENERGY",
    "ELECTRIC_VEHICLES",
    "WATER_POLLUTION",
    "AI_IN_EDUCATION",
    "CYBERSECURITY",
    "OTHER",
]

# External examples from topics outside the five supported categories.
EXTERNAL_EXAMPLES = [
    {
        "id": "OTHER_01",
        "topic": "History",
        "text": (
            "The Roman Empire expanded across Europe and the Mediterranean. "
            "Its political institutions, military campaigns, and cultural "
            "influence shaped the history of many ancient societies."
        ),
    },
    {
        "id": "OTHER_02",
        "topic": "Sports",
        "text": (
            "Football teams use different tactical formations depending on "
            "their players and opponents. Coaches analyze passing accuracy, "
            "ball possession, and defensive performance during matches."
        ),
    },
    {
        "id": "OTHER_03",
        "topic": "Cooking",
        "text": (
            "Traditional bread preparation involves mixing flour, water, "
            "yeast, and salt. The dough is kneaded, allowed to rise, and "
            "baked until the crust becomes golden."
        ),
    },
    {
        "id": "OTHER_04",
        "topic": "Astronomy",
        "text": (
            "Astronomers study distant galaxies, stars, and planetary "
            "systems to understand the origin and evolution of the universe. "
            "Telescopes collect light from objects located millions of "
            "light-years away."
        ),
    },
    {
        "id": "OTHER_05",
        "topic": "Literature",
        "text": (
            "Literary analysis examines themes, characters, symbolism, "
            "and narrative structure in novels and short stories. "
            "Authors use different writing styles to communicate ideas."
        ),
    },
    {
        "id": "OTHER_06",
        "topic": "Tourism",
        "text": (
            "Tourism contributes to local economies through hotels, "
            "restaurants, museums, and cultural attractions. Visitors "
            "often choose destinations based on history, climate, "
            "and available activities."
        ),
    },
    {
        "id": "OTHER_07",
        "topic": "Psychology",
        "text": (
            "Human memory involves encoding, storing, and retrieving "
            "information. Psychological experiments examine how attention, "
            "sleep, and emotions influence memory performance."
        ),
    },
    {
        "id": "OTHER_08",
        "topic": "Agriculture",
        "text": (
            "Crop rotation is an agricultural practice in which farmers "
            "grow different crops in the same field across seasons. "
            "This practice can improve soil fertility and reduce pests."
        ),
    },
    {
        "id": "OTHER_09",
        "topic": "Music",
        "text": (
            "Music theory studies rhythm, melody, harmony, and musical "
            "composition. Different instruments produce sounds with "
            "distinct frequencies and timbres."
        ),
    },
    {
        "id": "OTHER_10",
        "topic": "Architecture",
        "text": (
            "Architectural design considers building structure, space, "
            "materials, lighting, and visual appearance. Modern architects "
            "combine functional requirements with artistic principles."
        ),
    },
    {
        "id": "OTHER_11",
        "topic": "Geology",
        "text": (
            "Geologists investigate rocks, minerals, and geological "
            "formations to understand how landscapes change over time. "
            "Earthquakes and volcanic activity are important geological "
            "processes."
        ),
    },
    {
        "id": "OTHER_12",
        "topic": "Fashion",
        "text": (
            "Fashion trends change according to cultural influences, "
            "consumer preferences, and seasonal collections. Designers "
            "select fabrics, colors, and shapes to create clothing."
        ),
    },
    {
        "id": "OTHER_13",
        "topic": "Linguistics",
        "text": (
            "Linguistics examines the structure and use of human language. "
            "Researchers study phonetics, grammar, semantics, and how "
            "languages change across generations."
        ),
    },
    {
        "id": "OTHER_14",
        "topic": "Economics",
        "text": (
            "Macroeconomics examines inflation, unemployment, national "
            "income, and economic growth. Governments use fiscal and "
            "monetary policies to influence economic activity."
        ),
    },
    {
        "id": "OTHER_15",
        "topic": "Marine Biology",
        "text": (
            "Marine biologists study ocean organisms, coral reefs, "
            "fish populations, and marine ecosystems. Their research "
            "examines biodiversity and the behavior of aquatic species."
        ),
    },
]


def evaluate_external_classification():
    """Evaluate classification on external OTHER examples."""

    agent = ClassificationAgent()

    y_true = []
    y_pred = []
    records = []

    print("\nEXTERNAL CLASSIFICATION EVALUATION")
    print("=" * 65)

    for index, example in enumerate(EXTERNAL_EXAMPLES, start=1):
        result = agent.classify(example["text"])

        expected_label = "OTHER"
        predicted_label = result["label"]

        y_true.append(expected_label)
        y_pred.append(predicted_label)

        correct = expected_label == predicted_label

        records.append({
            "id": example["id"],
            "topic": example["topic"],
            "expected_label": expected_label,
            "predicted_label": predicted_label,
            "correct": correct,
            "confidence": result["confidence"],
        })

        print(f"\n[{index}/{len(EXTERNAL_EXAMPLES)}] {example['topic']}")
        print("Expected:", expected_label)
        print("Predicted:", predicted_label)
        print("Best similarity:", round(result["confidence"], 4))
        print("Result:", "CORRECT" if correct else "INCORRECT")

    accuracy = accuracy_score(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        labels=TOPIC_LABELS,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=TOPIC_LABELS,
    )

    other_correct = sum(
        prediction == "OTHER" for prediction in y_pred
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save individual predictions.
    csv_path = OUTPUT_DIR / "classification_external_predictions.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "id",
                "topic",
                "expected_label",
                "predicted_label",
                "correct",
                "confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(records)

    # Save the evaluation report.
    report_path = OUTPUT_DIR / "classification_external_report.txt"

    with report_path.open("w", encoding="utf-8") as file:
        file.write("EXTERNAL CLASSIFICATION EVALUATION\n")
        file.write("Evaluation type: Out-of-scope OTHER examples\n")
        file.write(f"Total examples: {len(y_true)}\n")
        file.write(f"Correct OTHER predictions: {other_correct}\n")
        file.write(f"OTHER recall: {accuracy:.4f}\n")
        file.write(f"Accuracy: {accuracy:.4f}\n\n")
        file.write("Classification Report:\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(str(matrix))
        file.write("\nLabel order:\n")
        file.write(", ".join(TOPIC_LABELS))
        file.write(
            "\n\nNote: This is an initial out-of-scope test using "
            "15 manually written examples. It does not represent "
            "a large independent research-paper benchmark."
        )

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)
    print("Total examples:", len(y_true))
    print("Correct OTHER predictions:", other_correct)
    print(f"OTHER recall: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nClassification Report:")
    print(report)
    print("Confusion Matrix:")
    print(matrix)

    print("\nResults saved:")
    print(csv_path)
    print(report_path)


if __name__ == "__main__":
    evaluate_external_classification()
