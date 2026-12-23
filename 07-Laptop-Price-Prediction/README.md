# Project 2: Laptop Price Prediction (Regression)

End-to-end Machine Learning regression project predicting laptop prices from hardware and system specifications using `laptopData.csv`.

## Contents
- `laptop_price_prediction.ipynb` — Complete, executed Jupyter Notebook covering:
  1. **Data Loading & Exploration** (cleaning 16,372 empty Excel columns, inspecting `head`, `tail`, `shape`, `info`, `describe`, numerical/categorical columns, target `Price`).
  2. **Data Cleaning** (handling `'?'` placeholders, `Unnamed: 0`, 29 duplicate rows, type conversions for `Inches`/`Ram`/`Weight`, standardizing `OpSys`/`Cpu`/`Memory`/`Gpu`, and correcting impossible `Inches`/`Weight_kg` entry errors).
  3. **Data Visualization** (4 visualizations, each with Question, Chart, Interpretation, and Conclusion).
  4. **Encoding** (Ordinal Label Encoding + `LabelEncoder`, and One-Hot Encoding via `pd.get_dummies`).
  5. **Feature & Target Separation** (`X`, `y`).
  6. **Train-Test Split** (80/20 split, `random_state=42`).
  7. **Feature Scaling** (`StandardScaler` fitted on training set only).
  8. **Model Building** (Linear Regression, KNN, SVR, Decision Tree, Random Forest, LightGBM, XGBoost).
  9. **Model Evaluation** (MAE, MSE, RMSE, R² Score).
  10. **Model Comparison** (ranked summary table and comparison plots).
  11. **Hyperparameter Tuning & Feature Importance** (`GridSearchCV` 5-fold CV on Random Forest Regressor, before vs. after comparison, and top-15 feature importance chart).

## Running the Notebook
Open `laptop_price_prediction.ipynb` in VS Code or Jupyter using the Anaconda Python interpreter (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `lightgbm`, `xgboost`).
