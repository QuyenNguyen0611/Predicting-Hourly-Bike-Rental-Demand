# Predicting Hourly Bike Rental Demand

A machine learning portfolio project (MADS-ML Machine Learning module) that builds and evaluates regression models to forecast hourly bike-sharing demand, in order to support smarter bike redistribution logistics for a city bike-share operator.

## Aims

- Build a regression model that accurately predicts hourly bike rental counts from time, weather, and calendar features.
- Compare naive and trained baselines against two scikit-learn algorithms (KNN and Random Forest), then tune and select a final model.
- Assess the stability and reliability of the final model using bootstrap resampling, not just a single test-set score.

## Business Problem

A city bike-share authority currently redistributes bikes between stations using **fixed, static truck schedules**, which don't account for real fluctuations in demand. This causes:

- Empty stations (no bikes available for rental) or full stations (no docks to return bikes to)
- Unnecessary truck trips, wasting fuel and labor

**Proposed solution:** a model that predicts hourly bike demand, enabling the operator to move from static schedules to **data-driven, on-demand redistribution**.

**Value:**
- **Cost savings** — fewer unnecessary truck trips, lower fuel and labor costs
- **User satisfaction** — bikes and docks are more reliably available when and where needed
- **Sustainability** — fewer redistribution trips reduce emissions

**Evaluation metrics:** RMSE and R² were chosen — RMSE gives an interpretable error in rental counts per hour (directly relevant to over/under-supply), while R² indicates the proportion of demand variance the model explains, which is useful for comparing models overall.

## Dataset

[UCI Bike Sharing Dataset](https://doi.org/10.24432/C5W894) (Fanaee-T, 2013), licensed CC BY 4.0 — 17,379 hourly records from a Washington, D.C. bike-share system over two years (2011–2012).

- **Target:** `cnt` — total hourly bike rentals
- **Features:** season, year, month, hour, holiday, weekday, working day, weather situation, temperature, felt temperature, humidity, windspeed

## Tasks & Approach

The notebook (`experiments.ipynb`) follows the 8 required portfolio tasks:

1. **Context** — business scenario and evaluation criteria (RMSE, R²)
2. **Data** — loading and describing the UCI Bike Sharing dataset
3. **Initial Data Analysis (IDA)** — checked for missing values/duplicates (none found); explored demand patterns by season, year, and time of day (two commuting peaks around 8 AM and 5–6 PM); right-skewed target
4. **EDA & Preprocessing**
   - 50% / 25% / 25% train / validation / test split (fixed `random_state=42`)
   - Dropped `atemp` and `mnth` due to high correlation with `temp` and `season`
   - Capped outliers in `temp`, `hum`, `windspeed` at the 1st/99th percentiles
   - Applied a **Box-Cox transformation** to the target to correct skewness (best among log, square-root, and Box-Cox)
   - One-Hot Encoding for linear models, Ordinal Encoding for KNN/Random Forest (empirically better for tree/distance-based models)
5. **First Impressions** — baselines vs. algorithms, all evaluated on the same split:
   - **B1:** Mean baseline (`DummyRegressor`)
   - **B2:** Linear Regression
   - **A1:** K-Nearest Neighbors Regressor
   - **A2:** Random Forest Regressor
6. **Hyperparameter Optimization & Model Selection**
   - Validation curves for `n_neighbors` (KNN) and `n_estimators` / `max_features` (Random Forest)
   - Grid search around the promising ranges identified in the validation curves
   - Final model selected: **tuned Random Forest** (`n_estimators=200`, `max_features=0.7`)
7. **Model Evaluation — Bootstrap Aggregation**
   - 30 bootstrap resamples of the combined train+validation data
   - Final model retrained and re-evaluated on the fixed held-out test set for each resample
   - Distribution, mean, standard deviation, and 95% confidence intervals of RMSE/R² reported and visualized

## Techniques

- **Language / library:** Python, scikit-learn (`Pipeline`, `ColumnTransformer`)
- **Preprocessing:** `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`, Box-Cox transform, outlier capping
- **Models:** `DummyRegressor`, `LinearRegression`, `KNeighborsRegressor`, `RandomForestRegressor`
- **Model selection:** validation curves + grid search
- **Evaluation:** RMSE, R², bootstrap aggregation with 95% confidence intervals
- **Visualization:** matplotlib, seaborn

## Results

| Model | RMSE | R² |
|---|---|---|
| B1: Mean baseline | 5.30 | ~0 |
| B2: Linear Regression | 2.33 | ~0.81 |
| A1: KNN (default) | 1.48 | 0.922 |
| A2: Random Forest (default) | 1.24 | 0.945 |
| A2: Random Forest (tuned) | **1.21** | **0.948** |

*(RMSE reported on the Box-Cox-transformed target scale.)*

- Linear Regression already captured a strong linear signal (R² ≈ 0.81) over the mean baseline, but non-linear models (KNN, Random Forest) clearly outperformed it — confirming demand patterns involve non-linear relationships and feature interactions.
- The **tuned Random Forest** (n_estimators=200, max_features=0.7) was selected as the final model: lowest RMSE, highest R² (≈94.8% of variance explained), a ~48% RMSE reduction over the linear baseline, robust to outliers, and inexpensive to train (~6 seconds).
- Hyperparameter tuning gave only a marginal gain over Random Forest's defaults, suggesting the default configuration was already close to optimal for this dataset.
- **Bootstrap aggregation (30 resamples)** confirmed the model is stable: RMSE and R² were tightly distributed around the Task 6 test results, with narrow 95% confidence intervals and R² staying above 0.94 in every run.

## Limitations

- **Single city, aggregated data:** trained on city-wide demand from one system (Washington, D.C.); doesn't capture station-level demand patterns needed for truck-route-level decisions.
- **Static model:** trained once on historical data with no mechanism to adapt to shifting demand (e.g., urban development, behavior changes) — would need periodic retraining in production.
- **Random (non-temporal) train/test split:** since the data is a time series, a random split can leak information across time; a time-based split (e.g., train on Year 1, test on Year 2) would give a more realistic estimate of real-world performance.
- Only a single validation split was used for hyperparameter tuning rather than cross-validation.

## Future Work

- **Feature importance / selection** (e.g., permutation importance) to simplify the model, especially important if scaled to multi-station data with many more features.
- **Time-series cross-validation** (walk-forward / blocked CV) to respect temporal ordering and better reflect real deployment conditions.
- **Gradient-boosted trees** (XGBoost / LightGBM) as stronger, more scalable non-linear candidates.
- **Station-level modeling** to make redistribution recommendations directly actionable for logistics planners, rather than city-wide aggregates.

## Repository Structure

```
├── experiments.ipynb   # Main notebook: all 8 portfolio tasks
└── README.md
```

## Data Source & License

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894 — licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).
