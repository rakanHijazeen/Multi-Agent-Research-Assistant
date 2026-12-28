
"""Evaluate Cross-Encoder on new holdout examples."""

from sentence_transformers import CrossEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from evaluation.relevance_holdout_data import get_holdout_data


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
THRESHOLD = -10.0


def run_holdout_test():
    model = CrossEncoder(MODEL_NAME)
    evaluation_data = get_holdout_data()

    y_true = []
    y_pred = []

    print("\nCROSS-ENCODER HOLDOUT EVALUATION")
    print("=" * 65)
    print(f"Threshold: {THRESHOLD}")

    for index, (query, document, expected_label) in enumerate(
        evaluation_data, start=1
    ):
        score = float(model.predict([(query, document)])[0])

        expected = 1 if expected_label == "relevant" else 0
        predicted = 1 if score > THRESHOLD else 0

        y_true.append(expected)
        y_pred.append(predicted)

        expected_name = "relevant" if expected else "irrelevant"
        predicted_name = "relevant" if predicted else "irrelevant"

        status = "CORRECT" if expected == predicted else "INCORRECT"

        print(f"\nExample {index}")
        print(f"Expected: {expected_name}")
        print(f"Predicted: {predicted_name}")
        print(f"Score: {score:.4f}")
        print(f"Status: {status}")

    print("\n" + "=" * 65)
    print("HOLDOUT METRICS")
    print("=" * 65)

    print(f"Total examples: {len(evaluation_data)}")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[1, 0],
            target_names=["relevant", "irrelevant"],
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=[1, 0],
        )
    )


if __name__ == "__main__":
    run_holdout_test()
