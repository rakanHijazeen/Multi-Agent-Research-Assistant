
"""Analyze different thresholds for Cross-Encoder relevance scores."""

from sentence_transformers import CrossEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from evaluation.relevance_evaluation import get_evaluation_data


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

THRESHOLDS = [
    -10,
    -8,
    -6,
    -4,
    -2,
    -1,
    0,
    0.5,
    1,
    2,
]


def run_threshold_analysis():
    model = CrossEncoder(MODEL_NAME)
    evaluation_data = get_evaluation_data()

    y_true = []
    scores = []

    print("\nCALCULATING CROSS-ENCODER SCORES")
    print("=" * 65)

    for query, document, expected_label in evaluation_data:
        expected = 0 if expected_label == "irrelevant" else 1

        score = float(model.predict([(query, document)])[0])

        y_true.append(expected)
        scores.append(score)

    print(f"Total examples: {len(y_true)}")

    print("\nTHRESHOLD COMPARISON")
    print("=" * 85)
    print(
        f"{'Threshold':<12}"
        f"{'Accuracy':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1-score':<12}"
    )
    print("-" * 85)

    for threshold in THRESHOLDS:
        y_pred = [
            1 if score > threshold else 0
            for score in scores
        ]

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(
            y_true, y_pred, zero_division=0
        )
        recall = recall_score(
            y_true, y_pred, zero_division=0
        )
        f1 = f1_score(
            y_true, y_pred, zero_division=0
        )

        print(
            f"{threshold:<12.2f}"
            f"{accuracy:<12.4f}"
            f"{precision:<12.4f}"
            f"{recall:<12.4f}"
            f"{f1:<12.4f}"
        )


if __name__ == "__main__":
    run_threshold_analysis()
