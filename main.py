from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.train_baseline import train_baseline
from src.train_gradient_boosting import train_gradient_boosting
from src.evaluate import compare_models
from src.explainability import generate_partial_dependence
from src.utils import create_output_directory, print_heading


def main():

    try:

        create_output_directory()

        print_heading("TASK 10 - COMPLEX RELATIONSHIPS")

        # Load data
        df = load_data("data/titanic.csv")

        # Preprocess data
        (
            X_train,
            X_val,
            X_test,
            y_train,
            y_val,
            y_test,
            preprocessor
        ) = preprocess_data(df)

        # Train Logistic Regression
        (
            baseline_model,
            baseline_validation,
            baseline_test
        ) = train_baseline(
            X_train,
            X_val,
            X_test,
            y_train,
            y_val,
            y_test,
            preprocessor
        )

        # Train Gradient Boosting
        (
            gb_model,
            gb_validation,
            gb_test,
            best_params
        ) = train_gradient_boosting(
            X_train,
            X_val,
            X_test,
            y_train,
            y_val,
            y_test,
            preprocessor
        )

        # Compare models
        compare_models(
            baseline_validation,
            baseline_test,
            gb_validation,
            gb_test
        )

        # Generate PDPs
        generate_partial_dependence(
            gb_model,
            X_train
        )

        print_heading("TASK COMPLETED SUCCESSFULLY")

    except Exception as error:

        print("\nPipeline Failed")
        print(error)


if __name__ == "__main__":

    main()