# Diabetes Prediction System

> ⚠️ **Disclaimer:** This project is for **educational purposes only**. It is **not** a medical diagnostic tool and must not be used to make medical decisions. Always consult a qualified healthcare professional for medical advice.

**Course project – Group 5**
**Notebook:** `ML_Project_Group5.ipynb`
**Dataset:** Pima Indians Diabetes Dataset (768 patients, 8 medical measurements, binary outcome)

---

## 1. Overview

This project predicts whether a patient belongs to the **diabetes-positive** or **diabetes-negative** class from selected medical measurements. A classification model is trained on the Pima Indians Diabetes Dataset and integrated into an interactive prediction form inside the notebook. The result is shown in a colour-coded, user-friendly format together with the estimated probability.

## 2. Dataset

| Feature | Description |
|---|---|
| `Pregnancies` | Number of times pregnant |
| `Glucose` | Plasma glucose concentration (mg/dL) |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skin-fold thickness (mm) |
| `Insulin` | 2-hour serum insulin (mu U/ml) |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Family-history score |
| `Age` | Age in years |
| `Outcome` (target) | 0 = diabetes-negative, 1 = diabetes-positive |

Class balance: 500 negative, 268 positive.

**Missing values:** In `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` and `BMI`, a value of `0` is physiologically impossible and means "not measured". The pipeline converts these zeros to missing values and imputes them with the median.

**Data loading order:**
1. Path in the `PIMA_CSV` environment variable, if set
2. `diabetes.csv` in the notebook folder
3. A fallback download URL (requires internet access)

Both headered and headerless versions of the CSV are supported.

## 3. Method

Every model is wrapped in the same scikit-learn `Pipeline`:

```
zeros → missing  →  median imputation  →  standard scaling  →  classifier
```

Because preprocessing lives inside the pipeline, the test set, the prediction form and any new data receive exactly the same treatment, which avoids data leakage.

**Algorithms compared**

- Logistic Regression
- Random Forest
- Gradient Boosting
- SVM (RBF kernel)
- K-Nearest Neighbors

**Evaluation**

- Stratified 80/20 train/test split (`random_state=42`)
- Metrics on the held-out test set: Accuracy, Precision, Recall, F1, ROC-AUC
- 5-fold cross-validated ROC-AUC on the training set
- **Default model** = the algorithm with the highest cross-validated ROC-AUC (selected on training data only, not on the test set)
- Predicted class = **positive** when P(diabetes) ≥ 0.5

## 4. Features

### Core requirements

| Requirement | Where in the notebook |
|---|---|
| Classification model on the assigned dataset | Section 4 – training |
| Appropriate algorithm selection | Section 4 – five models compared, best chosen by cross-validation |
| User interface accepting the input features | Section 6 – prediction form (`ipywidgets`) |
| Trained model integrated into the application | Section 6 – form calls the trained pipelines |
| Predicted class in a user-friendly format | Section 6 – coloured result box and probability gauge |
| Educational / non-diagnostic disclaimer | Shown with every prediction (`DISCLAIMER`) |

### Additional features implemented

1. **Algorithm comparison:** every prediction also shows the probability from all five models and how many predict the positive class.
2. **Interactive charts:** Plotly bar chart of metrics, ROC curves (click the legend to hide/show), confusion matrix heatmap and gauge.
3. **Model-performance dashboard:** Section 5, with a dropdown to switch models.
4. **Feature importance:** permutation importance (drop in ROC-AUC) per model.
5. **Prediction history:** every prediction is logged with time, inputs, model, probability and class, and can be exported to CSV.

## 5. Requirements and setup

- Python 3.9+
- Packages: `numpy`, `pandas`, `scikit-learn`, `plotly`, `ipywidgets`, `jupyter` (or JupyterLab)

```bash
pip install numpy pandas scikit-learn plotly ipywidgets jupyter
```

Place `diabetes.csv` next to the notebook (or set `PIMA_CSV` to its path), then launch:

```bash
jupyter notebook ML_Project_Group5.ipynb
```

If Plotly charts don't render in classic Jupyter Notebook, uncomment these lines in the setup cell:

```python
import plotly.io as pio; pio.renderers.default = "notebook"
```

## 6. How to use

1. Run all cells from top to bottom (**Kernel → Restart & Run All**).
2. Go to **Section 6 – Prediction form**.
3. Enter the patient measurements. Entering `0` for Glucose, BloodPressure, SkinThickness, Insulin or BMI means *unknown* and is imputed automatically.
4. Choose an algorithm (the best cross-validated model is selected by default).
5. Click **Predict** to see the predicted class, probability gauge and the comparison across all algorithms.
6. Re-run the **Prediction history** cell to refresh the table. Call `show_history(save=True)` to export it to `prediction_history.csv`.

## 7. Limitations

- Small dataset (768 rows) and a small test set (154 rows), so differences between models are modest and results vary with the random split.
- The dataset covers a specific population (Pima Indian women aged 21 and over), so the model may not generalise to other groups.
- The model outputs a statistical estimate from eight measurements, not a diagnosis.
- Prediction history is kept in memory and is lost when the kernel restarts unless exported.
- The interface runs inside Jupyter; it is not a standalone web application.

## 8. Project structure

```
.
├── ML_Project_Group5.ipynb   # Full project: data, training, dashboard, prediction form
├── diabetes.csv              # Pima Indians Diabetes Dataset (add this file)
├── prediction_history.csv    # Created only if you export the history
└── README.md
```

## 9. Team

Group 5 – *add member names here*
