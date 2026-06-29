# PlaceMux Task 10 – Complex Relationships

## Objective

The objective of this project is to identify and model complex, non-linear relationships in the Titanic dataset using a Gradient Boosting Classifier. The performance of the non-linear model is compared with a Logistic Regression baseline to determine whether the additional complexity results in a meaningful improvement. Partial Dependence Plots are also generated to improve model interpretability.

---

## Project Structure

```
placemux-task10/

│── data/
│   └── titanic.csv

│── outputs/
│   ├── baseline_metrics.txt
│   ├── gradient_boosting_metrics.txt
│   ├── comparison_report.txt
│   ├── partial_dependence_age.png
│   ├── partial_dependence_fare.png
│   └── partial_dependence_pclass.png

│── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train_baseline.py
│   ├── train_gradient_boosting.py
│   ├── evaluate.py
│   ├── explainability.py
│   └── utils.py

│── main.py
│── requirements.txt
│── README.md
└── .gitignore
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib

---

## Machine Learning Models

### Baseline Model

* Logistic Regression

### Non-Linear Model

* Gradient Boosting Classifier

---

## Features Used

* Pclass
* Sex
* Age
* Fare
* Embarked

---

## Workflow

1. Load dataset
2. Validate dataset
3. Preprocess data
4. Split into Training, Validation and Test sets
5. Train Logistic Regression
6. Train Gradient Boosting with GridSearchCV
7. Compare both models
8. Generate Partial Dependence Plots
9. Save reports and plots

---

## Output Files

* baseline_metrics.txt
* gradient_boosting_metrics.txt
* comparison_report.txt
* partial_dependence_age.png
* partial_dependence_fare.png
* partial_dependence_pclass.png

---

## Edge Case Handling

* Dataset existence check
* Empty dataset validation
* Missing target column validation
* Missing feature validation
* Automatic outputs folder creation
* Exception handling during training
* Exception handling during explainability generation

---

## Results

Gradient Boosting achieved better validation and test performance than Logistic Regression, demonstrating that modelling non-linear relationships improves predictive performance on the Titanic dataset.

---

## Author

Nitika 
