
"""Evaluation metrics for the Classification Agent."""

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from agents.classification.classifier import ClassificationAgent


def evaluate_classification():
    """Evaluate classification using a small manually labeled dataset."""

    test_data = [
        ("Solar panels convert sunlight into electricity.", "SOLAR_ENERGY"),
        ("Photovoltaic cells generate power from sunlight.", "SOLAR_ENERGY"),
        ("Electric cars use rechargeable batteries.", "ELECTRIC_VEHICLES"),
        ("EV charging stations provide electricity to vehicles.", "ELECTRIC_VEHICLES"),
        ("Plastic waste contaminates rivers and oceans.", "WATER_POLLUTION"),
        ("Wastewater discharge reduces water quality.", "WATER_POLLUTION"),
        ("AI tools support personalized student learning.", "AI_IN_EDUCATION"),
        ("Machine learning can improve educational systems.", "AI_IN_EDUCATION"),
        ("Phishing attacks threaten personal data.", "CYBERSECURITY"),
        ("Firewalls help protect computer networks.", "CYBERSECURITY"),
        ("Ancient Roman architecture used stone columns.", "OTHER"),
        ("Traditional cooking methods vary across cultures.", "OTHER"),
    ]

    agent = ClassificationAgent()

    y_true = []
    y_pred = []

    print("\nDETAILED CLASSIFICATION PREDICTIONS")
    print("=" * 70)

    for index, (text, expected_label) in enumerate(test_data, start=1):
        result = agent.classify(text)
        predicted_label = result["label"]

        y_true.append(expected_label)
        y_pred.append(predicted_label)

        status = "CORRECT" if expected_label == predicted_label else "INCORRECT"

        print(f"\nExample {index}: {text}")
        print(f"Expected:   {expected_label}")
        print(f"Predicted:  {predicted_label}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Result:     {status}")

    labels = [
        "SOLAR_ENERGY",
        "ELECTRIC_VEHICLES",
        "WATER_POLLUTION",
        "AI_IN_EDUCATION",
        "CYBERSECURITY",
        "OTHER",
    ]

    print("\nCLASSIFICATION EVALUATION")
    print("=" * 50)

    print("Total test samples:", len(test_data))
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=labels))


if __name__ == "__main__":
    evaluate_classification()
