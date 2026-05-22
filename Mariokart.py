# ============================================
# QUESTION 9 — Simple Linear Regression
# ============================================

# Import libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats

# ============================================
# Step 1: Load dataset
# ============================================

df = pd.read_csv("mariokart.csv")

# View first rows
print(df.head())

# ============================================
# PART (a)
# Scatterplot
# ============================================

plt.figure(figsize=(8,6))

sns.scatterplot(
    x="wheels",
    y="total_pr",
    data=df
)

plt.title("Scatterplot of Wheels vs Total Auction Price")
plt.xlabel("Number of Wii Wheels")
plt.ylabel("Final Auction Price (USD)")

plt.show()

# ============================================
# Optional regression line plot
# ============================================

plt.figure(figsize=(8,6))

sns.regplot(
    x="wheels",
    y="total_pr",
    data=df
)

plt.title("Regression Plot of Wheels vs Total Price")
plt.xlabel("Number of Wii Wheels")
plt.ylabel("Final Auction Price (USD)")

plt.show()

# ============================================
# PART (b)
# Fit linear regression model
# ============================================

model = smf.ols(
    formula="total_pr ~ wheels",
    data=df
).fit()

# ============================================
# Step 2: Display regression summary
# ============================================

print(model.summary())

# ============================================
# Step 3: Regression coefficients
# ============================================

intercept = model.params["Intercept"]
slope = model.params["wheels"]

print("\nIntercept:", intercept)
print("Slope:", slope)

# ============================================
# Regression equation
# ============================================

print("\nRegression Equation:")
print(f"total_pr = {intercept:.3f} + {slope:.3f}(wheels)")

# ============================================
# PART (c)
# R-squared
# ============================================

r_squared = model.rsquared
adj_r_squared = model.rsquared_adj

print("\nR-squared:", r_squared)
print("Adjusted R-squared:", adj_r_squared)

# ============================================
# PART (d)
# Residual analysis
# ============================================

# Residuals and fitted values
residuals = model.resid
fitted = model.fittedvalues

# ============================================
# Residual plot
# ============================================

plt.figure(figsize=(8,6))

sns.scatterplot(
    x=fitted,
    y=residuals
)

plt.axhline(0, linestyle="--")

plt.title("Residual Plot")
plt.xlabel("Fitted Values")
plt.ylabel("Residuals")

plt.show()

# ============================================
# Q-Q plot for normality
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
# Optional interpretation prompts
# ============================================

print("\nInterpretation Guide:")
print("- Positive slope = higher wheels associated with higher price")
print("- Larger R-squared = stronger predictive usefulness")
print("- Residuals should appear randomly scattered")
print("- Q-Q plot points should follow straight line approximately")
