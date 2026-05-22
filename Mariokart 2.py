
# Import libraries
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

# ============================================
# Step 1: Load dataset
# ============================================

df = pd.read_csv("mariokart.csv")

# ============================================
# Step 2: Check variable names
# ============================================

print(df.columns)

# ============================================
# Step 3: Convert categorical variables
# into numeric dummy variables
# ============================================

# cond: new / used
df["cond_new"] = np.where(df["cond"] == "new", 1, 0)

# stock_photo: yes / no
df["photo_yes"] = np.where(df["stock_photo"] == "yes", 1, 0)

# ============================================
# PART (a)
# Multiple regression model
# ============================================

model1 = smf.ols(
    formula="""
    total_pr ~ cond_new + photo_yes + duration + wheels
    """,
    data=df
).fit()

# ============================================
# Step 4: Print regression summary
# ============================================

print(model1.summary())

# ============================================
# Step 5: Extract coefficients
# ============================================

intercept = model1.params["Intercept"]
b1 = model1.params["cond_new"]
b2 = model1.params["photo_yes"]
b3 = model1.params["duration"]
b4 = model1.params["wheels"]

print("\nIntercept:", intercept)
print("cond_new coefficient:", b1)
print("photo_yes coefficient:", b2)
print("duration coefficient:", b3)
print("wheels coefficient:", b4)

# ============================================
# Step 6: Regression equation
# ============================================

print("\nEstimated Regression Equation:")

print(
    f"total_pr = {intercept:.3f}"
    f" + {b1:.3f}(cond_new)"
    f" + {b2:.3f}(photo_yes)"
    f" + {b3:.3f}(duration)"
    f" + {b4:.3f}(wheels)"
)

# ============================================
# PART (b)
# Interpretation helper
# ============================================

print("\nInterpretation:")
print("- cond_new compares new vs used listings")
print("- wheels coefficient adjusts for other variables")
print("- Compare wheels coefficient with Question 9")

# ============================================
# PART (c)
# Model comparison using Adjusted R^2
# ============================================

# Full model
full_model = smf.ols(
    formula="""
    total_pr ~ cond_new + photo_yes + duration + wheels
    """,
    data=df
).fit()

# Reduced model (remove duration)
reduced_model1 = smf.ols(
    formula="""
    total_pr ~ cond_new + photo_yes + wheels
    """,
    data=df
).fit()

# Reduced model (remove stock photo)
reduced_model2 = smf.ols(
    formula="""
    total_pr ~ cond_new + duration + wheels
    """,
    data=df
).fit()

# ============================================
# Step 7: Compare adjusted R-squared
# ============================================

print("\nAdjusted R-squared Comparison")

print("Full model:", full_model.rsquared_adj)
print("Without duration:", reduced_model1.rsquared_adj)
print("Without stock_photo:", reduced_model2.rsquared_adj)

# ============================================
# Step 8: Compare p-values
# ============================================

print("\nFull Model P-values")
print(full_model.pvalues)

# ============================================
# Step 9: Final model suggestion
# ============================================

print("\nModel Selection Guide:")
print("- Higher adjusted R^2 is preferred")
print("- Variables with large p-values may be removed")
print("- Choose simplest model with strong explanatory power")
