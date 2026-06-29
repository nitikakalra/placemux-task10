import os
import matplotlib.pyplot as plt

from sklearn.inspection import PartialDependenceDisplay


def generate_partial_dependence(model, X_train):
    """
    Generate Partial Dependence Plots.
    """

    os.makedirs("outputs", exist_ok=True)

    try:

        fitted_preprocessor = model.named_steps["preprocessor"]

        classifier = model.named_steps["classifier"]

        X_processed = fitted_preprocessor.transform(X_train)

        feature_names = fitted_preprocessor.get_feature_names_out()

        selected_features = [
            "num__Age",
            "num__Fare",
            "cat__Pclass_1"
        ]

        for feature in selected_features:

            if feature not in feature_names:
                print(f"{feature} not found.")
                continue

            feature_index = list(feature_names).index(feature)

            fig, ax = plt.subplots(figsize=(7, 5))

            PartialDependenceDisplay.from_estimator(

                classifier,

                X_processed,

                [feature_index],

                feature_names=feature_names,

                ax=ax

            )

            plt.tight_layout()

            filename = feature.replace("__", "_")

            plt.savefig(
                f"outputs/partial_dependence_{filename}.png"
            )

            plt.close()

            print(
                f"PDP saved for {feature}"
            )

    except Exception as e:

        print(
            f"Unable to generate PDPs : {e}"
        )