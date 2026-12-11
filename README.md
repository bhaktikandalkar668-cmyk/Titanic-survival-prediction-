# Titanic Survival Prediction

## Project Overview
This project uses Machine Learning to predict whether a passenger survived the Titanic disaster based on passenger information such as age, gender, passenger class, family details, and fare.

It demonstrates a complete Machine Learning workflow, including data preprocessing, exploratory data analysis, model training, evaluation, feature engineering, hyperparameter tuning, and prediction.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Google Colab

## Dataset
The project uses the Titanic dataset (`titanic.csv`).

The target variable is:
- `0` – Not Survived
- `1` – Survived

## Project Workflow

### 1. Data Exploration
- Loaded and inspected the dataset.
- Analysed missing values and duplicate records.
- Explored survival patterns using visualisations.

### 2. Data Preprocessing
- Handled missing numerical values using median imputation.
- Handled missing categorical values using most-frequent imputation.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.

### 3. Model Training
Trained and compared:
- Logistic Regression
- Decision Tree Classifier

### 4. Feature Engineering
Created additional features:
- FamilySize
- IsAlone
- Title
- FarePerPerson

### 5. Hyperparameter Tuning
Used GridSearchCV with 5-fold cross-validation to optimise the Logistic Regression pipeline.

Best parameters:
- C: 1
- Class Weight: None
- Solver: lbfgs

## Model Performance

Results on the held-out test dataset:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.45% | 79.31% | 66.67% | 72.44% |
| Decision Tree | 75.98% | 74.07% | 57.97% | 65.04% |
| Improved Logistic Regression | **85.47%** | **84.13%** | **76.81%** | **80.30%** |

The improved Logistic Regression model achieved the best results among the evaluated models.

## Saved Model and Prediction

The final trained pipeline is saved as:

`improved_logistic_regression.pkl`

The model was successfully loaded using Joblib and tested for predictions.

The saved pipeline includes preprocessing and the trained classifier. It expects the engineered input features used during training.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/bhaktikandalkar668-cmyk/Titanic-survival-prediction-
cd titanic-survival-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the notebook

Open `Improved_model.ipynb` in Google Colab or Jupyter Notebook.

Make sure `titanic.csv` is available in the working directory, then execute the notebook cells in order.

### 4. Load the saved model

```python
import joblib

model = joblib.load("improved_logistic_regression.pkl")

print("Model loaded successfully!")
```

## Repository Structure

```text
titanic-survival-prediction/
│
├── Improved_model.ipynb
├── titanic.csv
├── improved_logistic_regression.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Conclusion

This project demonstrates the complete process of developing a Machine Learning classification model, from data exploration and preprocessing to evaluation and prediction.

The improved Logistic Regression model achieved **85.47% accuracy and an 80.30% F1-score** on the held-out test dataset.

**Domain:** Machine Learning  
**Project:** Titanic Survival Prediction  
**Final Algorithm:** Logistic Regression
