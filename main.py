import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, RepeatedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV, ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import statsmodels.api as sm


# ============================================================
# CONFIGURATION
# ============================================================
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
N_REPEATS = 3  # For RepeatedKFold

# Features to exclude from analysis (empty = use all features)
# Examples:
#   []                              -> Model A: all features
#   ['ldl']                         -> Model B: drop LDL
#   ['cholesterol']                 -> Model C: drop cholesterol
#   ['cholesterol', 'chol_hdl_ratio'] -> Model D: LDL only, no ratio
EXCLUDE_FEATURES = ['cholesterol', 'chol_hdl_ratio']


# ============================================================
# DATA LOADING
# ============================================================
def load_data():
    """Load and prepare the diabetes dataset."""
    diabetes = load_diabetes(scaled=False)
    df = pd.DataFrame(diabetes.data, columns=[
        'age', 'sex', 'bmi', 'bp', 'cholesterol', 'ldl', 'hdl', 'chol_hdl_ratio', 'log_triglycerides', 'glucose'
    ])
    df['target'] = diabetes.target
    return df


def prepare_data(df, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Split data (scaling handled by Pipeline)."""
    X = df.drop('target', axis=1)
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X, y, X_train, X_test, y_train, y_test


def apply_feature_exclusions(X, X_train, X_test, exclude_features):
    """Drop excluded features from full and split datasets."""
    if not exclude_features:
        return X, X_train, X_test, []

    missing = [f for f in exclude_features if f not in X.columns]
    if missing:
        print(f"\nWarning: excluded features not found and ignored: {missing}")

    cols_to_drop = [f for f in exclude_features if f in X.columns]
    X_filtered = X.drop(columns=cols_to_drop)
    X_train_filtered = X_train.drop(columns=cols_to_drop)
    X_test_filtered = X_test.drop(columns=cols_to_drop)

    if X_filtered.shape[1] == 0:
        raise ValueError("All features were excluded; please keep at least one feature.")

    return X_filtered, X_train_filtered, X_test_filtered, cols_to_drop


def create_pipeline(alpha=None, l1_ratio=None):
    """
    Create a Pipeline that handles scaling + ElasticNet.
    This prevents data leakage by ensuring scaling happens inside CV folds.
    """
    if alpha is not None and l1_ratio is not None:
        # Fixed hyperparameters
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=RANDOM_STATE)
    else:
        # Use CV to find best hyperparameters with RepeatedKFold
        cv = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
        model = ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0],
            alphas=np.logspace(-4, 1, 50),
            cv=cv,
            random_state=RANDOM_STATE
        )

    return Pipeline([
        ('scaler', StandardScaler()),
        ('elasticnet', model)
    ])


# ============================================================
# 1. EXPLORATORY DATA ANALYSIS
# ============================================================
def run_eda(df):
    """Run exploratory data analysis."""
    print("="*50)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*50)

    print(f"\nDataset shape: {df.shape}")
    print(f"\n{df.head()}")
    print(f"\n{df.describe()}")

    # Correlation heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Feature Correlations')
    plt.tight_layout()
    plt.show()


# ============================================================
# 2. ELASTICNET MODEL
# ============================================================
def run_elasticnet(X, X_train, X_test, y_train, y_test, excluded_features=None):
    """Train and evaluate ElasticNet model using Pipeline."""
    print("="*50)
    print("ELASTICNET MODEL (with Pipeline)")
    print("="*50)
    print(f"Using RepeatedKFold: {N_SPLITS} splits × {N_REPEATS} repeats = {N_SPLITS * N_REPEATS} total fits")
    if excluded_features:
        print(f"Excluded features: {excluded_features}")
    print(f"Training on {X.shape[1]} features: {list(X.columns)}")

    # Create and fit pipeline
    pipeline = create_pipeline()
    pipeline.fit(X_train, y_train)

    # Get the fitted ElasticNet model from pipeline
    elastic_net = pipeline.named_steps['elasticnet']

    y_pred = pipeline.predict(X_test)

    print(f"\nBest alpha: {elastic_net.alpha_:.4f}")
    print(f"Best l1_ratio: {elastic_net.l1_ratio_:.2f}")
    print(f"\nTest Metrics:")
    print(f"  R² Score: {r2_score(y_test, y_pred):.4f}")
    print(f"  MAE: {mean_absolute_error(y_test, y_pred):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")

    # Cross-validation score on full training set
    cv = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='r2')
    print(f"\nCross-validation R² (on training set):")
    print(f"  Mean: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    print(f"\nFeature Coefficients:")
    for name, coef in sorted(zip(X.columns, elastic_net.coef_), key=lambda x: abs(x[1]), reverse=True):
        print(f"  {name:20s}: {coef:+.4f}")

    # Visualize coefficients
    plt.figure(figsize=(10, 6))
    coef_df = pd.DataFrame({'feature': X.columns, 'coefficient': elastic_net.coef_})
    coef_df = coef_df.sort_values('coefficient')
    plt.barh(coef_df['feature'], coef_df['coefficient'],
             color=['red' if c < 0 else 'green' for c in coef_df['coefficient']])
    plt.xlabel('Coefficient')
    plt.title('ElasticNet Feature Coefficients')
    plt.tight_layout()
    plt.show()

    return pipeline, y_pred


# ============================================================
# 3. DIAGNOSTIC PLOTS
# ============================================================
def run_diagnostics(y_test, y_pred):
    """Run diagnostic plots for model evaluation."""
    print("="*50)
    print("DIAGNOSTIC PLOTS")
    print("="*50)

    residuals = y_test - y_pred

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. Prediction vs Actual
    axes[0].scatter(y_test, y_pred, alpha=0.6, edgecolors='black', linewidth=0.5)
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0].set_xlabel('Actual')
    axes[0].set_ylabel('Predicted')
    axes[0].set_title('Predicted vs Actual')

    # 2. Residual plot
    axes[1].scatter(y_pred, residuals, alpha=0.6, edgecolors='black', linewidth=0.5)
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Predicted Values')
    axes[1].set_ylabel('Residuals')
    axes[1].set_title('Residual Plot')

    # 3. Residual distribution
    sns.histplot(residuals, kde=True, ax=axes[2])
    axes[2].set_xlabel('Residuals')
    axes[2].set_title('Residual Distribution')

    plt.tight_layout()
    plt.show()

    print(f"\nResidual Statistics:")
    print(f"  Mean: {residuals.mean():.4f} (should be ~0)")
    print(f"  Std:  {residuals.std():.4f}")
    print(f"  Skew: {residuals.skew():.4f} (0 = symmetric)")


# ============================================================
# 4. OLS SIGNIFICANCE (P-VALUES)
# ============================================================
def run_ols_significance(X, X_train, y_train):
    """Run OLS model for p-values and confidence intervals."""
    print("="*50)
    print("OLS FEATURE SIGNIFICANCE")
    print("="*50)

    # Scale training data for OLS
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    X_train_sm = sm.add_constant(X_train_scaled)
    ols_model = sm.OLS(y_train, X_train_sm).fit()

    print(ols_model.summary())

    print("\n" + "="*50)
    print("Coefficient Summary with Confidence Intervals")
    print("="*50)
    feature_names = ['intercept'] + list(X.columns)
    conf_int = ols_model.conf_int()
    for i, name in enumerate(feature_names):
        coef = ols_model.params.iloc[i]
        pval = ols_model.pvalues.iloc[i]
        ci_low = conf_int.iloc[i, 0]
        ci_high = conf_int.iloc[i, 1]
        sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
        print(f"  {name:20s}: {coef:+8.2f}  (p={pval:.4f}) [{ci_low:+8.2f}, {ci_high:+8.2f}] {sig}")

    print("\nSignificance: *** p<0.001, ** p<0.01, * p<0.05")
    return ols_model


# ============================================================
# 5. BOOTSTRAP ELASTICNET
# ============================================================
def run_bootstrap(X, y, n_bootstrap=500, alpha=None, l1_ratio=None):
    """
    Bootstrap analysis for ElasticNet coefficients using Pipeline.

    Returns confidence intervals, selection frequency, and coefficient distributions.
    """
    print("="*50)
    print(f"BOOTSTRAP ANALYSIS ({n_bootstrap} iterations)")
    print("="*50)
    print("\nRunning bootstrap with Pipeline (no leakage)... this may take a moment.")

    n_features = X.shape[1]
    bootstrap_coefs = np.zeros((n_bootstrap, n_features))

    for i in range(n_bootstrap):
        # Resample with replacement
        indices = np.random.choice(len(X), size=len(X), replace=True)
        X_boot = X.iloc[indices]
        y_boot = y.iloc[indices]

        # Create pipeline (handles scaling internally)
        pipeline = create_pipeline(alpha=alpha, l1_ratio=l1_ratio)
        pipeline.fit(X_boot, y_boot)

        # Extract coefficients from the pipeline
        bootstrap_coefs[i, :] = pipeline.named_steps['elasticnet'].coef_

        if (i + 1) % 100 == 0:
            print(f"  Completed {i + 1}/{n_bootstrap} iterations")

    # Calculate statistics
    coef_mean = bootstrap_coefs.mean(axis=0)
    coef_std = bootstrap_coefs.std(axis=0)
    ci_lower = np.percentile(bootstrap_coefs, 2.5, axis=0)
    ci_upper = np.percentile(bootstrap_coefs, 97.5, axis=0)
    selection_freq = (bootstrap_coefs != 0).mean(axis=0) * 100

    # Print results
    print("\n" + "-"*80)
    print(f"{'Feature':<20} {'Mean':>10} {'Std':>10} {'95% CI':<25} {'Select%':>10}")
    print("-"*80)

    # Sort by absolute mean coefficient
    sorted_idx = np.argsort(np.abs(coef_mean))[::-1]

    for idx in sorted_idx:
        name = X.columns[idx]
        ci_crosses_zero = ci_lower[idx] <= 0 <= ci_upper[idx]
        stability = "stable" if not ci_crosses_zero and selection_freq[idx] > 80 else "unstable" if ci_crosses_zero else ""
        print(f"  {name:<20} {coef_mean[idx]:>+8.2f} {coef_std[idx]:>10.2f} [{ci_lower[idx]:>+8.2f}, {ci_upper[idx]:>+8.2f}] {selection_freq[idx]:>8.1f}%  {stability}")

    print("-"*80)
    print("\nInterpretation:")
    print("  - Select%: How often coefficient ≠ 0 (higher = more reliable)")
    print("  - 'stable': CI doesn't cross zero AND selected >80% of time")
    print("  - 'unstable': CI crosses zero (effect might be zero)")

    # Visualization: Coefficient distributions
    n_cols = min(5, n_features)
    n_rows = int(np.ceil(n_features / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    for idx in range(n_features):
        ax = axes[idx]
        ax.hist(bootstrap_coefs[:, idx], bins=30, edgecolor='black', alpha=0.7)
        ax.axvline(x=0, color='red', linestyle='--', lw=2)
        ax.axvline(x=coef_mean[idx], color='blue', linestyle='-', lw=2)
        ax.axvline(x=ci_lower[idx], color='green', linestyle=':', lw=1.5)
        ax.axvline(x=ci_upper[idx], color='green', linestyle=':', lw=1.5)
        ax.set_title(f'{X.columns[idx]}')
        ax.set_xlabel('Coefficient')

    for ax in axes[n_features:]:
        ax.axis('off')

    plt.suptitle('Bootstrap Coefficient Distributions\n(red=0, blue=mean, green=95% CI)', y=1.02)
    plt.tight_layout()
    plt.show()

    # Summary plot: CI bars
    plt.figure(figsize=(10, 6))
    y_pos = np.arange(n_features)
    sorted_features = [X.columns[i] for i in sorted_idx]
    sorted_means = coef_mean[sorted_idx]
    sorted_ci_lower = ci_lower[sorted_idx]
    sorted_ci_upper = ci_upper[sorted_idx]

    colors = ['green' if not (sorted_ci_lower[i] <= 0 <= sorted_ci_upper[i]) else 'gray'
              for i in range(n_features)]

    plt.barh(y_pos, sorted_means, xerr=[sorted_means - sorted_ci_lower, sorted_ci_upper - sorted_means],
             color=colors, capsize=5, alpha=0.7)
    plt.yticks(y_pos, sorted_features)
    plt.axvline(x=0, color='red', linestyle='--', lw=2)
    plt.xlabel('Coefficient')
    plt.title('Bootstrap 95% Confidence Intervals\n(green = significant, gray = CI crosses zero)')
    plt.tight_layout()
    plt.show()

    return bootstrap_coefs, coef_mean, ci_lower, ci_upper, selection_freq


# ============================================================
# 6. CHOLESTEROL VS LDL COMPARISON
# ============================================================
def run_cholesterol_comparison(df):
    """
    Compare three models:
    A: All features (baseline)
    B: Total cholesterol only (drop LDL)
    C: LDL only (drop total cholesterol)

    Tests whether total cholesterol or LDL is more informative.
    """
    print("="*60)
    print("CHOLESTEROL VS LDL COMPARISON")
    print("="*60)
    print("\nComparing:")
    print("  Model A: All features (cholesterol + LDL)")
    print("  Model B: Total cholesterol only (drop LDL)")
    print("  Model C: LDL only (drop total cholesterol)")
    print("  Model D: LDL only, no chol_hdl_ratio")
    print()

    y = df['target']

    def train_model(X, y):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )

        # Use Pipeline to prevent leakage
        pipeline = create_pipeline()
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        # Extract the ElasticNet model for coefficients
        model = pipeline.named_steps['elasticnet']

        return model, y_test, y_pred, X.columns

    # Model A: All features
    X_a = df.drop('target', axis=1)
    model_a, y_test, y_pred_a, cols_a = train_model(X_a, y)

    # Model B: Drop LDL (keep cholesterol)
    X_b = df.drop(['target', 'ldl'], axis=1)
    model_b, _, y_pred_b, cols_b = train_model(X_b, y)

    # Model C: Drop cholesterol (keep LDL)
    X_c = df.drop(['target', 'cholesterol'], axis=1)
    model_c, _, y_pred_c, cols_c = train_model(X_c, y)

    # Model D: Drop cholesterol and chol_hdl_ratio (keep LDL only)
    X_d = df.drop(['target', 'cholesterol', 'chol_hdl_ratio'], axis=1)
    model_d, _, y_pred_d, cols_d = train_model(X_d, y)

    # Results
    results = [
        ('A (All features)', model_a, y_pred_a, cols_a, ['cholesterol', 'ldl']),
        ('B (Cholesterol only)', model_b, y_pred_b, cols_b, ['cholesterol']),
        ('C (LDL only)', model_c, y_pred_c, cols_c, ['ldl']),
        ('D (LDL, no ratio)', model_d, y_pred_d, cols_d, ['ldl']),
    ]

    metrics = []
    for name, model, y_pred, cols, highlight in results:
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        metrics.append((name, r2, rmse, mae))

        print("-"*60)
        print(f"MODEL {name}")
        print("-"*60)
        print(f"  Features: {list(cols)}")
        print(f"  Best alpha: {model.alpha_:.4f}, l1_ratio: {model.l1_ratio_:.2f}")
        print(f"  R² Score:   {r2:.4f}")
        print(f"  RMSE:       {rmse:.4f}")
        print(f"  MAE:        {mae:.4f}")
        print(f"\n  Coefficients:")
        for feat, coef in sorted(zip(cols, model.coef_), key=lambda x: abs(x[1]), reverse=True):
            marker = " <--" if feat in highlight else ""
            print(f"    {feat:20s}: {coef:+.4f}{marker}")
        print()

    # Comparison summary
    print("="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    print(f"{'Model':<25} {'R²':>10} {'MAE':>10} {'RMSE':>10}")
    print("-"*60)
    for name, r2, rmse, mae in metrics:
        print(f"{name:<25} {r2:>10.4f} {mae:>10.4f} {rmse:>10.4f}")
    print("-"*60)

    # Find best
    best_idx = np.argmax([m[1] for m in metrics])
    print(f"\n→ Best model: {metrics[best_idx][0]} (R² = {metrics[best_idx][1]:.4f})")

    r2_a, r2_b, r2_c, r2_d = metrics[0][1], metrics[1][1], metrics[2][1], metrics[3][1]

    if r2_b > r2_c:
        print("  Total cholesterol is more informative than LDL alone.")
    elif r2_c > r2_b:
        print("  LDL is more informative than total cholesterol alone.")
    else:
        print("  Both provide similar predictive power.")

    if r2_a > max(r2_b, r2_c) + 0.01:
        print("  Keeping both features provides meaningful improvement.")
    else:
        print("  Dropping one may be acceptable (minimal loss).")

    if r2_c > r2_d + 0.01:
        print("  chol_hdl_ratio adds value beyond LDL alone.")
    else:
        print("  chol_hdl_ratio provides minimal additional value over LDL.")

    # Visualization
    _, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, (name, model, y_pred, cols, highlight) in zip(axes, results):
        coef_df = pd.DataFrame({'feature': cols, 'coefficient': model.coef_})
        coef_df = coef_df.sort_values('coefficient')
        colors = ['blue' if f in highlight else 'gray' for f in coef_df['feature']]
        ax.barh(coef_df['feature'], coef_df['coefficient'], color=colors, alpha=0.7)
        ax.axvline(x=0, color='red', linestyle='--')
        ax.set_xlabel('Coefficient')
        r2 = r2_score(y_test, y_pred)
        ax.set_title(f'Model {name}\n(R²={r2:.4f})')

    plt.suptitle('Blue = cholesterol/LDL features', y=1.02)
    plt.tight_layout()
    plt.show()

    return model_a, model_b, model_c, model_d


# ============================================================
# 7. RUN ALL
# ============================================================
def run_all():
    """Run the complete analysis pipeline."""
    df = load_data()
    X, y, X_train, X_test, y_train, y_test = prepare_data(df)
    try:
        X_model, X_train_model, X_test_model, excluded = apply_feature_exclusions(
            X, X_train, X_test, EXCLUDE_FEATURES
        )
    except ValueError as exc:
        print(f"\nError: {exc}")
        return

    run_eda(df)
    pipeline, y_pred = run_elasticnet(
        X_model, X_train_model, X_test_model, y_train, y_test, excluded_features=excluded
    )
    run_diagnostics(y_test, y_pred)
    run_ols_significance(X_model, X_train_model, y_train)

    # Extract alpha and l1_ratio from the fitted pipeline
    elastic_net = pipeline.named_steps['elasticnet']
    run_bootstrap(X_model, y, n_bootstrap=500, alpha=elastic_net.alpha_, l1_ratio=elastic_net.l1_ratio_)


# ============================================================
# MENU
# ============================================================
def main():
    """Interactive menu for running different analyses."""
    df = load_data()
    X, y, X_train, X_test, y_train, y_test = prepare_data(df)
    try:
        X_model, X_train_model, X_test_model, excluded = apply_feature_exclusions(
            X, X_train, X_test, EXCLUDE_FEATURES
        )
    except ValueError as exc:
        print(f"\nError: {exc}")
        return

    pipeline = None
    y_pred = None

    exclude_display = EXCLUDE_FEATURES if EXCLUDE_FEATURES else "None"
    menu = f"""
============================================================
DIABETES ELASTICNET ANALYSIS (Pipeline + RepeatedKFold)
============================================================
Config: random_state={RANDOM_STATE}, test_size={TEST_SIZE}, cv={N_SPLITS}×{N_REPEATS}
Exclude features (for modeling): {exclude_display}
------------------------------------------------------------
1. Exploratory Data Analysis (EDA + Heatmap)
2. Train ElasticNet Model
3. Diagnostic Plots (requires #2 first)
4. OLS Significance (p-values)
5. Bootstrap Analysis (requires #2 first, ~1 min)
6. Cholesterol vs LDL Comparison
7. Run All
0. Exit
============================================================
"""

    while True:
        print(menu)
        choice = input("Select option: ").strip()

        if choice == '1':
            run_eda(df)
        elif choice == '2':
            pipeline, y_pred = run_elasticnet(
                X_model, X_train_model, X_test_model, y_train, y_test, excluded_features=excluded
            )
        elif choice == '3':
            if y_pred is None:
                print("\n⚠ Please run ElasticNet model first (option 2)")
            else:
                run_diagnostics(y_test, y_pred)
        elif choice == '4':
            run_ols_significance(X_model, X_train_model, y_train)
        elif choice == '5':
            if pipeline is None:
                print("\n⚠ Please run ElasticNet model first (option 2)")
            else:
                elastic_net = pipeline.named_steps['elasticnet']
                run_bootstrap(
                    X_model, y, n_bootstrap=500, alpha=elastic_net.alpha_, l1_ratio=elastic_net.l1_ratio_
                )
        elif choice == '6':
            run_cholesterol_comparison(df)
        elif choice == '7':
            run_all()
        elif choice == '0':
            print("Goodbye!")
            break
        else:
            print("\n⚠ Invalid option, please try again")


if __name__ == "__main__":
    main()
