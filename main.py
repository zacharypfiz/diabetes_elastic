import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import statsmodels.api as sm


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


def prepare_data(df, test_size=0.2, random_state=42):
    """Split and scale the data."""
    X = df.drop('target', axis=1)
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X, y, X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler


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
def run_elasticnet(X, X_train_scaled, X_test_scaled, y_train, y_test):
    """Train and evaluate ElasticNet model."""
    print("="*50)
    print("ELASTICNET MODEL")
    print("="*50)

    elastic_net = ElasticNetCV(
        l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0],
        alphas=np.logspace(-4, 1, 50),
        cv=5,
        random_state=42
    )
    elastic_net.fit(X_train_scaled, y_train)

    y_pred = elastic_net.predict(X_test_scaled)

    print(f"\nBest alpha: {elastic_net.alpha_:.4f}")
    print(f"Best l1_ratio: {elastic_net.l1_ratio_:.2f}")
    print(f"\nTest Metrics:")
    print(f"  R² Score: {r2_score(y_test, y_pred):.4f}")
    print(f"  MAE: {mean_absolute_error(y_test, y_pred):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")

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

    return elastic_net, y_pred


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
def run_ols_significance(X, X_train_scaled, y_train):
    """Run OLS model for p-values and confidence intervals."""
    print("="*50)
    print("OLS FEATURE SIGNIFICANCE")
    print("="*50)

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
    Bootstrap analysis for ElasticNet coefficients.

    Returns confidence intervals, selection frequency, and coefficient distributions.
    """
    print("="*50)
    print(f"BOOTSTRAP ANALYSIS ({n_bootstrap} iterations)")
    print("="*50)
    print("\nRunning bootstrap... this may take a moment.")

    n_features = X.shape[1]
    bootstrap_coefs = np.zeros((n_bootstrap, n_features))

    scaler = StandardScaler()

    for i in range(n_bootstrap):
        # Resample with replacement
        indices = np.random.choice(len(X), size=len(X), replace=True)
        X_boot = X.iloc[indices]
        y_boot = y.iloc[indices]

        # Scale
        X_boot_scaled = scaler.fit_transform(X_boot)

        # Fit model (use fixed alpha/l1_ratio if provided, otherwise CV)
        if alpha is not None and l1_ratio is not None:
            from sklearn.linear_model import ElasticNet
            model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        else:
            model = ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0],
                alphas=np.logspace(-4, 1, 20),  # Fewer alphas for speed
                cv=3,  # Fewer folds for speed
                random_state=42
            )

        model.fit(X_boot_scaled, y_boot)
        bootstrap_coefs[i, :] = model.coef_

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
    fig, axes = plt.subplots(2, 5, figsize=(15, 8))
    axes = axes.flatten()

    for idx, ax in enumerate(axes):
        ax.hist(bootstrap_coefs[:, idx], bins=30, edgecolor='black', alpha=0.7)
        ax.axvline(x=0, color='red', linestyle='--', lw=2)
        ax.axvline(x=coef_mean[idx], color='blue', linestyle='-', lw=2)
        ax.axvline(x=ci_lower[idx], color='green', linestyle=':', lw=1.5)
        ax.axvline(x=ci_upper[idx], color='green', linestyle=':', lw=1.5)
        ax.set_title(f'{X.columns[idx]}')
        ax.set_xlabel('Coefficient')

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
# 6. RUN ALL
# ============================================================
def run_all():
    """Run the complete analysis pipeline."""
    df = load_data()
    X, y, X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = prepare_data(df)

    run_eda(df)
    elastic_net, y_pred = run_elasticnet(X, X_train_scaled, X_test_scaled, y_train, y_test)
    run_diagnostics(y_test, y_pred)
    run_ols_significance(X, X_train_scaled, y_train)
    run_bootstrap(X, y, n_bootstrap=500, alpha=elastic_net.alpha_, l1_ratio=elastic_net.l1_ratio_)


# ============================================================
# MENU
# ============================================================
def main():
    """Interactive menu for running different analyses."""
    df = load_data()
    X, y, X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = prepare_data(df)

    elastic_net = None
    y_pred = None

    menu = """
============================================================
DIABETES ELASTICNET ANALYSIS
============================================================
1. Exploratory Data Analysis (EDA + Heatmap)
2. Train ElasticNet Model
3. Diagnostic Plots (requires #2 first)
4. OLS Significance (p-values)
5. Bootstrap Analysis (requires #2 first, ~1 min)
6. Run All
0. Exit
============================================================
"""

    while True:
        print(menu)
        choice = input("Select option: ").strip()

        if choice == '1':
            run_eda(df)
        elif choice == '2':
            elastic_net, y_pred = run_elasticnet(X, X_train_scaled, X_test_scaled, y_train, y_test)
        elif choice == '3':
            if y_pred is None:
                print("\n⚠ Please run ElasticNet model first (option 2)")
            else:
                run_diagnostics(y_test, y_pred)
        elif choice == '4':
            run_ols_significance(X, X_train_scaled, y_train)
        elif choice == '5':
            if elastic_net is None:
                print("\n⚠ Please run ElasticNet model first (option 2)")
            else:
                run_bootstrap(X, y, n_bootstrap=500, alpha=elastic_net.alpha_, l1_ratio=elastic_net.l1_ratio_)
        elif choice == '6':
            run_all()
        elif choice == '0':
            print("Goodbye!")
            break
        else:
            print("\n⚠ Invalid option, please try again")


if __name__ == "__main__":
    main()
