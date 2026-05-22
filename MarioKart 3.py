# ============================================
# QUESTION 11 — Model Diagnostics & Prediction
# ============================================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats

# ============================================
# Step 1: Load dataset
# ============================================

df = pd.read_csv("mariokart.csv")

# ============================================
# Step 2: Create dummy variables
# ============================================

df["cond_new"] = np.where(df["cond"] == "new", 1, 0)
df["photo_yes"] = np.where(df["stock_photo"] == "yes", 1, 0)

# ============================================
# Step 3: Fit preferred regression model
# Preferred model:
# total_pr ~ cond_new + photo_yes + wheels
# ============================================

model = smf.ols(
    formula="""
    total_pr ~ cond_new + photo_yes + wheels
    """,
    data=df
).fit()

# ============================================
# Step 4: Get fitted values and residuals
# ============================================

fitted = model.fittedvalues
residuals = model.resid

# ============================================
# PART (a)
# Residual Plot
# ============================================

plt.figure(figsize=(8,6))

plt.scatter(fitted, residuals)

plt.axhline(0, color="red", linestyle="--")

plt.xlabel("Fitted Values")
plt.ylabel("Residuals")
plt.title("Residuals vs Fitted Values")

plt.show()

# ============================================
# PART (b)
# Q-Q Plot
# ============================================

plt.figure(figsize=(8,6))

stats.probplot(
    residuals,
    dist="norm",
    plot=plt
)

plt.title("Q-Q Plot of Residuals")

plt.show()

# ============================================
# Histogram of Residuals
# ============================================

plt.figure(figsize=(8,6))

plt.hist(
    residuals,
    bins=20,
    edgecolor="black"
)

plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.title("Histogram of Residuals")

plt.show()

# ============================================
# Step 5: Standardized residuals
# ============================================

influence = model.get_influence()

standard_residuals = influence.resid_studentized_internal

# ============================================
# Step 6: Identify unusual residuals
# ============================================

outliers = np.where(np.abs(standard_residuals) > 2)

print("\nObservations with |standardized residual| > 2:")
print(outliers)

# ============================================
# PART (c)
# Leverage and Influence
# ============================================

# Leverage values
leverage = influence.hat_matrix_diag

# Cook's distance
cooks = influence.cooks_distance[0]

# ============================================
# Step 7: High leverage observations
# ============================================

high_leverage = np.where(
    leverage > (2 * (model.df_model + 1) / len(df))
)

print("\nHigh leverage observations:")
print(high_leverage)

# ============================================
# Step 8: Influential observations
# ============================================

influential = np.where(cooks > 4 / len(df))

print("\nInfluential observations (Cook's Distance):")
print(influential)

# ============================================
# Step 9: Diagnostics table
# ============================================

diagnostics = pd.DataFrame({
    "Leverage": leverage,
    "Cooks_Distance": cooks,
    "Std_Residual": standard_residuals
})

print("\nTop 10 Diagnostic Observations")

print(
    diagnostics.sort_values(
        by="Cooks_Distance",
        ascending=False
    ).head(10)
)

# ============================================
# Interpretation guide
# ============================================

print("\nInterpretation Guide:")
print("- Random scatter supports linearity")
print("- Equal spread supports constant variance")
print("- Q-Q plot close to line supports normality")
print("- Large standardized residuals may indicate outliers")
print("- High leverage points have unusual predictor values")
print("- Influential points strongly affect the model")

# ============================================
# Keep plots open
# ============================================
