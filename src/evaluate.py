import os


def compare_models(
    baseline_validation,
    baseline_test,
    gb_validation,
    gb_test
):
    """
    Compare Logistic Regression and Gradient Boosting models.
    """

    os.makedirs("outputs", exist_ok=True)

    report_path = "outputs/comparison_report.txt"

    with open(report_path, "w") as file:

        file.write("=" * 70 + "\n")
        file.write("MODEL COMPARISON REPORT\n")
        file.write("=" * 70 + "\n\n")

        file.write("Validation Performance\n")
        file.write("-" * 70 + "\n")

        for metric in baseline_validation.keys():

            baseline = baseline_validation[metric]
            boosting = gb_validation[metric]

            file.write(f"{metric}\n")
            file.write(f"  Logistic Regression : {baseline:.4f}\n")
            file.write(f"  Gradient Boosting   : {boosting:.4f}\n\n")

        file.write("=" * 70 + "\n")
        file.write("Test Performance\n")
        file.write("=" * 70 + "\n\n")

        for metric in baseline_test.keys():

            baseline = baseline_test[metric]
            boosting = gb_test[metric]

            file.write(f"{metric}\n")
            file.write(f"  Logistic Regression : {baseline:.4f}\n")
            file.write(f"  Gradient Boosting   : {boosting:.4f}\n\n")

        improvement = (
            gb_test["Accuracy"] -
            baseline_test["Accuracy"]
        ) * 100

        file.write("=" * 70 + "\n")
        file.write("Conclusion\n")
        file.write("=" * 70 + "\n\n")

        if improvement > 0:

            file.write(
                f"Gradient Boosting improved test accuracy by "
                f"{improvement:.2f}% compared to Logistic Regression.\n\n"
            )

            file.write(
                "The additional model complexity is justified because "
                "the Gradient Boosting model captures non-linear "
                "relationships while maintaining good generalisation "
                "on unseen data."
            )

        else:

            file.write(
                "Gradient Boosting did not produce a significant "
                "improvement over Logistic Regression.\n\n"
            )

            file.write(
                "Therefore, the simpler Logistic Regression model "
                "remains preferable due to its interpretability "
                "and lower complexity."
            )

    print("\nComparison report saved successfully.")