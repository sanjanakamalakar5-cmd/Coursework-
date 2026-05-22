# ============================================
# Q-Q Plot / Histogram of Residuals
# ============================================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats

# ============================================
# Load dataset
# ============================================

df = pd.read_csv("mariokart.csv")

# ============================================
# Create dummy variables
# ============================================

df["cond_new"] = np.where(df["cond"] == "new", 1, 0)
df["photo_yes"] = np.where(df["stock_photo"] == "yes", 1, 0)

# ============================================
# Fit preferred regression model
# ============================================

model = smf.ols(
    formula="""
    total_pr ~ cond_new + photo_yes + wheels
    """,
    data=df
).fit()

# ============================================
# Get residuals
# ============================================

residuals = model.resid

# ============================================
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
# Standardized residuals
# ============================================

influence = model.get_influence()

standard_residuals = influence.resid_studentized_internal

# ============================================
# Find unusually large residuals
# Rule: |standardized residual| > 2
# ============================================

outliers = np.where(np.abs(standard_residuals) > 2)[0]

print("\nObservations with unusually large residuals:")
print(outliers)

# ============================================
# Print actual residual values
# ============================================

for i in outliers:
    print("\nObservation:", i)
    print("Standardized Residual:", standard_residuals[i])
    print(df.iloc[i])

# ============================================
# Keep graphs open
# ============================================

input("\nPress Enter to close...")
