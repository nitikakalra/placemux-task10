import os

from sklearn.pipeline import Pipeline

from sklearn.ensemble import GradientBoostingClassifier

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def train_gradient_boosting(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    preprocessor
):

    os.makedirs(
        "outputs",
        exist_ok=True
    )

    pipeline = Pipeline(

        steps=[

            (
                "preprocessor",
                preprocessor
            ),

            (
                "classifier",

                GradientBoostingClassifier(
                    random_state=42
                )
            )

        ]
    )

    parameters = {

        "classifier__n_estimators":

        [
            50,
            100,
            150
        ],

        "classifier__learning_rate":

        [
            0.05,
            0.1,
            0.2
        ],

        "classifier__max_depth":

        [
            2,
            3,
            4
        ]

    }

    search = GridSearchCV(

        estimator=pipeline,

        param_grid=parameters,

        cv=5,

        scoring="accuracy",

        n_jobs=-1,

        return_train_score=True

    )

    search.fit(
        X_train,
        y_train
    )

    best_model = search.best_estimator_

    val_predictions = best_model.predict(
        X_val
    )

    test_predictions = best_model.predict(
        X_test
    )

    validation_results = {

        "Accuracy":
        accuracy_score(
            y_val,
            val_predictions
        ),

        "Precision":
        precision_score(
            y_val,
            val_predictions
        ),

        "Recall":
        recall_score(
            y_val,
            val_predictions
        ),

        "F1 Score":
        f1_score(
            y_val,
            val_predictions
        )

    }

    test_results = {

        "Accuracy":
        accuracy_score(
            y_test,
            test_predictions
        ),

        "Precision":
        precision_score(
            y_test,
            test_predictions
        ),

        "Recall":
        recall_score(
            y_test,
            test_predictions
        ),

        "F1 Score":
        f1_score(
            y_test,
            test_predictions
        )

    }

    print("\n")
    print("="*60)
    print("GRADIENT BOOSTING")
    print("="*60)

    print("\nBest Parameters")

    print(search.best_params_)

    print("\nValidation")

    for metric,value in validation_results.items():

        print(f"{metric:<12}: {value:.4f}")

    print("\nTest")

    for metric,value in test_results.items():

        print(f"{metric:<12}: {value:.4f}")

    with open(
        "outputs/gradient_boosting_metrics.txt",
        "w"
    ) as file:

        file.write(
            "GRADIENT BOOSTING\n\n"
        )

        file.write(
            f"Best Parameters\n{search.best_params_}\n\n"
        )

        file.write(
            "Validation Metrics\n"
        )

        for metric,value in validation_results.items():

            file.write(
                f"{metric}: {value:.4f}\n"
            )

        file.write("\n")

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
            "="*60+"\n\n"
        )

        file.write(
            "Test Metrics\n"
        )

        for metric,value in test_results.items():

            file.write(
                f"{metric}: {value:.4f}\n"
            )

        file.write("\n")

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

    print("\nGradient Boosting metrics saved.")

    return (

        best_model,

        validation_results,

        test_results,

        search.best_params_

    )