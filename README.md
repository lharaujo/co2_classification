# CO₂ emissions of new passenger cars: a classification model

**Live app:** https://co2-classification.streamlit.app

This was our team's final project for the Data Scientist programme at Université Paris 1 Panthéon-Sorbonne (Formation Continue) with DataScientest, 2024.

## What it does

The model predicts the CO₂ emission class of a new passenger car from a handful of its technical features. There are five classes, cut at the 20 % percentiles of WLTP emissions:

| Class | Description | g CO₂/km |
|---|---|---|
| 0 | very low | 12–124 |
| 1 | low | 124–134 |
| 2 | average | 134–146 |
| 3 | high | 146–159 |
| 4 | very high | 159–233 |

Only emissions while driving (WLTP, tank-to-wheel) are covered. Lifecycle emissions of the car are out of scope.

## Data

The data is the European Environment Agency (EEA) **2022 final dataset on CO₂ emissions of new passenger cars**. Manufacturers report their new fleets to the EEA every year under EU CO₂ standards.

- **Raw data:** 38 variables, 9,479,544 records.
- **Variables dropped:**
  - those with more than 75 % missing values;
  - those that hold the same value in every record.
- **Target:** `Ewltp (g/km)`, the specific CO₂ emissions under WLTP.
- **Features:** the technical vehicle variables. ID, country and manufacturer were kept for analysis.

The cleaned data is too large for this repository. The app loads it at runtime from [lharaujo/co2_data](https://github.com/lharaujo/co2_data).

## Approach

1. **Preparation:** we one-hot encoded the categorical variables, held out 20 % of the data as a test set and standardised the numerical features.
2. **Validation:** stratified K-fold cross-validation with 5 folds, to catch under- and over-fitting.
3. **Base models:**
   - grid search with KNN and Random Forest;
   - AdaBoost and XGBoost.

   We trained each model on the Italian subset (7.8 % of the data) and on the full dataset.
4. **Feature selection:** we used RFECV and dropped one of the two mass variables. The two axle widths were merged into one sum.
5. **Final model:** an XGBoost classifier with default parameters and five features:
   - fuel consumption;
   - vehicle mass;
   - engine power;
   - wheelbase;
   - the sum of the two axle widths.

### Competitor models (shown in the app)

- **MLP classifier** (Keras/TensorFlow): the same five features, min–max scaled.
- **XGBoost regressor:** predicts g CO₂/km directly, tuned with GridSearchCV. The best settings were `colsample_bytree=0.8`, `learning_rate=0.1`, `max_depth=10`, `n_estimators=200` and `subsample=1.0`.

The app shows each model's evaluation: the classification report, the confusion matrix, residuals and feature importances.

## Repository contents

| File | What it is |
|---|---|
| `co2_streamlit_app.py` | Streamlit app with six pages: Introduction, Data, Model, Competitor Models, Potential Improvements, Contributors |
| `requirements.txt` | Pinned Python dependencies |
| `xg_boost_clf_model` | Trained XGBoost classifier |
| `XG_Boost_regression_model.pkl` | Trained XGBoost regressor |
| `xg_boost_regression_y_pred.npy` | Regressor predictions on the test set |
| `df_xgboost_model_evaluation.csv` | Regressor evaluation metrics |
| `mlp_model.h5`, `mlp_model_history.json` | Trained MLP and its training history |

## Run it locally

```bash
git clone https://github.com/lharaujo/co2_classification.git
cd co2_classification
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run co2_streamlit_app.py
```

You need Python 3.10–3.12 to match TensorFlow 2.16. You also need an internet connection, because the data loads from `lharaujo/co2_data`.

## Possible improvements

- **Tuning:** a grid search over the classifier's hyperparameters. The final classifier uses default parameters.
- **Granularity:** more or fewer emission classes, depending on what a user of the predictions needs.

## Team

- Lena Andreessen
- Leo Hollnagel de Araújo (designed and built the Streamlit app)
- Marius Höckel
- Martha Loewe

The four of us cleaned the data, tested the models and chose the final one together.

**Mentor:** Romain Lesieur
