# Diabetes Progression Prediction with ElasticNet

Predict diabetes progression using regularized regression on the sklearn diabetes dataset.

## Quick Start

```bash
uv venv && source .venv/bin/activate
uv pip install numpy pandas matplotlib seaborn scikit-learn statsmodels
python main.py
```

---

## Why Feature Correlations?

A correlation heatmap answers: **"Which features move together?"**

| Correlation | Meaning |
|-------------|---------|
| +1.0 | Perfect positive (both increase together) |
| 0.0 | No relationship |
| -1.0 | Perfect negative (one up, other down) |

**Why it matters for modeling:**

1. **Multicollinearity detection** — Highly correlated features (e.g., cholesterol & LDL at ~0.90) provide redundant information. This inflates variance in coefficient estimates and makes interpretation unreliable.

2. **Feature selection hints** — If two features are highly correlated, you might drop one without losing predictive power.

3. **Target relationships** — Correlations with target reveal which features are likely predictors. High correlation ≠ causation, but it's a starting point.

---

## Diagnostic Plots

### 1. Predicted vs Actual

**Purpose:** Shows how well predictions match reality.

```
         |    * *
Predicted|   *  /    *
         |  * /  *
         | */
         |/_____________
              Actual
```

**Optimal shape:** Points clustered tightly along the diagonal line (y=x).

**What problems look like:**
- Points scattered far from line → poor predictions
- Curve instead of line → model missing non-linear relationships
- Predictions bunched in middle → model can't capture extreme values

---

### 2. Residual Plot

**Purpose:** Checks if errors are random (they should be).

```
         |   *     *
Residuals| *   * *   *
         |----0---------  ← should scatter around this
         |  *   *  *
         |     *
         |________________
            Predicted
```

**Optimal shape:** Random scatter around zero with constant spread.

**What problems look like:**
- **Funnel shape** → Heteroscedasticity (variance changes with prediction). Violates regression assumptions.
- **Curved pattern** → Missing non-linear relationship. Consider adding polynomial terms.
- **Clusters** → Possible subgroups in data that behave differently.

---

### 3. Residual Distribution

**Purpose:** Checks if errors follow a normal distribution.

```
        |     ___
  Count |   /     \
        |  /       \
        | /         \
        |/___________\___
           Residuals
```

**Optimal shape:** Bell curve (normal distribution) centered at zero.

**What problems look like:**
- **Skewed** → Outliers or missing variable. Predictions systematically off in one direction.
- **Multiple peaks** → Subgroups in data.
- **Heavy tails** → More extreme errors than expected. Model may be unstable.

---

## Bootstrap Analysis

### What is bootstrapping?

Bootstrapping answers: **"How stable are my results?"**

The idea: If you collected the data again, would you get similar coefficients? Since you can't re-collect, simulate it by resampling your existing data *with replacement*.

```
Original data:      [A, B, C, D, E]
Bootstrap sample 1: [A, A, C, D, E]  ← A appears twice, B missing
Bootstrap sample 2: [B, C, C, D, D]  ← C and D duplicated
... repeat 500 times
```

Each sample gives slightly different coefficients. The spread of these coefficients reveals uncertainty.

### What you get from bootstrap:

| Output | Meaning |
|--------|---------|
| **95% CI** | Range where true coefficient likely falls. Narrow = precise, wide = uncertain. |
| **Selection %** | How often ElasticNet kept this feature (coefficient ≠ 0). If only 50%, the feature is unreliable. |
| **Stability** | CI doesn't cross zero AND selected >80% → trustworthy feature. |

### Why bootstrap for ElasticNet specifically?

OLS gives you standard errors and p-values automatically. ElasticNet doesn't—regularization breaks those assumptions.

Bootstrap provides honest uncertainty estimates without assumptions about error distribution.

### Interpreting results:

```
Feature              Mean      95% CI              Select%
bmi                 +25.4    [+18.2, +32.1]        100.0%   stable
hdl                  -3.2    [-12.1, +5.8]          67.0%   unstable
```

- **bmi**: Always selected, CI doesn't cross zero → reliable predictor
- **hdl**: Sometimes dropped, CI crosses zero → effect might be zero

---

## ElasticNet Explained

### Why Scale Features Again?

The diabetes dataset is already standardized, but **we scale again after the train/test split** for a critical reason:

**Data leakage prevention.** If we use the full dataset's mean/std to scale, the test set "leaks" information into training. Instead:

- `fit_transform(X_train)` - learns mean/std from training data only
- `transform(X_test)` - applies those same values to test data

This simulates real-world deployment where you won't know future data statistics.

### Alpha (Regularization Strength)

Alpha controls **how much to penalize large coefficients**:

| Alpha | Effect |
|-------|--------|
| 0 | No regularization (ordinary least squares) |
| Small (0.001) | Light penalty, keeps most coefficients |
| Large (10) | Heavy penalty, shrinks coefficients toward zero |

We use `np.logspace(-4, 1, 50)` which creates 50 values from 0.0001 to 10, spaced logarithmically.

### L1 Ratio (Lasso vs Ridge Mix)

ElasticNet combines two penalty types:

- **L1 (Lasso)**: Can zero out coefficients completely → feature selection
- **L2 (Ridge)**: Shrinks coefficients but never to zero → handles correlated features

```
l1_ratio = 0.0  →  100% Ridge (L2 only)
l1_ratio = 0.5  →  50/50 mix
l1_ratio = 1.0  →  100% Lasso (L1 only)
```

### Cross-Validation (cv=5)

Instead of a single train/validation split, 5-fold CV:

```
Fold 1: [VAL][TRAIN][TRAIN][TRAIN][TRAIN]
Fold 2: [TRAIN][VAL][TRAIN][TRAIN][TRAIN]
Fold 3: [TRAIN][TRAIN][VAL][TRAIN][TRAIN]
Fold 4: [TRAIN][TRAIN][TRAIN][VAL][TRAIN]
Fold 5: [TRAIN][TRAIN][TRAIN][TRAIN][VAL]
```

Each fold validates on a different 20%. The final score averages all 5.

### Metrics

| Metric | What It Tells You |
|--------|-------------------|
| **R²** | % of variance explained. 0.5 = model explains 50% of target variability. |
| **RMSE** | Average error in target units. Penalizes large errors heavily. |
| **MAE** | Average absolute error. More robust to outliers than RMSE. |

**Tip:** If RMSE >> MAE, you have some very wrong predictions. If RMSE ≈ MAE, errors are consistent.

---

## Model Comparison: OLS vs ElasticNet

| Aspect | OLS | ElasticNet |
|--------|-----|------------|
| Coefficients | Unbiased but high variance with multicollinearity | Biased but lower variance |
| Feature selection | Keeps all features | Can zero out irrelevant features |
| P-values | Built-in | Use bootstrap |
| When to use | Few features, no multicollinearity | Many features, correlated predictors |

---

## Dataset Features

| Feature | Description |
|---------|-------------|
| age | Age in years |
| sex | Sex (binary) |
| bmi | Body mass index |
| bp | Average blood pressure |
| cholesterol | Total serum cholesterol |
| ldl | Low-density lipoproteins ("bad" cholesterol) |
| hdl | High-density lipoproteins ("good" cholesterol) |
| chol_hdl_ratio | Total cholesterol / HDL |
| log_triglycerides | Log of serum triglycerides |
| glucose | Blood sugar level |
| **target** | Disease progression after 1 year |
