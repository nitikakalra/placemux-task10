import os

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def train_baseline(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    preprocessor
):
    """
    Train Logistic Regression baseline model.
    """

    os.makedirs("outputs", exist_ok=True)

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    random_state=42,
                    max_iter=1000
                )
            )
        ]
    )

    try:

        model.fit(X_train, y_train)

        val_predictions = model.predict(X_val)
        test_predictions = model.predict(X_test)

        validation_results = {
            "Accuracy":
                accuracy_score(y_val, val_predictions),
            "Precision":
                precision_score(y_val, val_predictions),
            "Recall":
                recall_score(y_val, val_predictions),
            "F1 Score":
                f1_score(y_val, val_predictions)
        }

        test_results = {
            "Accuracy":
                accuracy_score(y_test, test_predictions),
            "Precision":
                precision_score(y_test, test_predictions),
            "Recall":
                recall_score(y_test, test_predictions),
            "F1 Score":
                f1_score(y_test, test_predictions)
        }

        print("\n" + "=" * 60)
        print("BASELINE MODEL : LOGISTIC REGRESSION")
        print("=" * 60)

        print("\nValidation Metrics")

        for metric, value in validation_results.items():
            print(f"{metric:<12}: {value:.4f}")

        print("\nTest Metrics")

        for metric, value in test_results.items():
            print(f"{metric:<12}: {value:.4f}")

        with open(
            "outputs/baseline_metrics.txt",
            "w"
        ) as file:

            file.write(
                "BASELINE MODEL\n"
            )

            file.write(
                "=" * 60 + "\n\n"
            )

            file.write(
                "Validation Metrics\n"
            )

            for metric, value in validation_results.items():
                file.write(
                    f"{metric}: {value:.4f}\n"
                )

            file.write("\n")

            file.write(
                "Validation Confusion Matrix\n"
            )

            file.write(
                str(
                    confusion_matrix(
                        y_val,
                        val_predictions
                    )
                )
            )

            file.write("\n\n")

            file.write(
                classification_report(
                    y_val,
                    val_predictions
                )
            )

            file.write("\n")

            file.write(
                "=" * 60 + "\n\n"
            )

            file.write(
                "Test Metrics\n"
            )

            for metric, value in test_results.items():
                file.write(
                    f"{metric}: {value:.4f}\n"
                )

            file.write("\n")

            file.write(
                "Test Confusion Matrix\n"
            )

            file.write(
                str(
                    confusion_matrix(
                        y_test,
                        test_predictions
                    )
                )
            )

            file.write("\n\n")

            file.write(
                classification_report(
                    y_test,
                    test_predictions
                )
            )

        print("\nBaseline metrics saved.")

        return (
            model,
            validation_results,
            test_results
        )

    except Exception as e:

        print(
            f"Baseline model failed : {e}"
        )

        raise