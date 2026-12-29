
"""Diagnostic evaluation of Cross-Encoder binary relevance."""

from sentence_transformers import CrossEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from evaluation.relevance_evaluation import get_evaluation_data


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
THRESHOLD = -10.0


def run_cross_encoder_test():
    model = CrossEncoder(MODEL_NAME)
    evaluation_data = get_evaluation_data()

    y_true = []
    y_pred = []

    print("\nCROSS-ENCODER BINARY RELEVANCE TEST")
    print("=" * 65)
    print(f"Threshold: {THRESHOLD}")

    for index, (query, document, expected_label) in enumerate(
        evaluation_data, start=1
    ):
        score = float(model.predict([(query, document)])[0])

        expected = (
            "irrelevant"
            if expected_label == "irrelevant"
            else "relevant"
        )

        predicted = (
            "relevant" if score > THRESHOLD else "irrelevant"
        )

        y_true.append(expected)
        y_pred.append(predicted)

        status = "CORRECT" if expected == predicted else "INCORRECT"

        print(f"\nExample {index}")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")
        print(f"Raw score: {score:.4f}")
        print(f"Status: {status}")

    print("\n" + "=" * 65)
    print("BINARY EVALUATION METRICS")
    print("=" * 65)

    print(f"Total examples: {len(evaluation_data)}")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=["relevant", "irrelevant"],
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=["relevant", "irrelevant"],
        )
    )


if __name__ == "__main__":
    run_cross_encoder_test()
