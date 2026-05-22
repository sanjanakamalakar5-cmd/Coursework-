# ============================================
# QUESTION 8 — Inference for Means
# ============================================

# Import libraries
import pandas as pd
import numpy as np
from scipy import stats

# ============================================
# Step 1: Load dataset
# ============================================

df = pd.read_csv("ncbirths.csv")

# ============================================
# Step 2: Keep only smoker/nonsmoker groups
# ============================================

df = df[df["habit"].isin(["smoker", "nonsmoker"])]

# ============================================
# PART (a)
# Mean and standard deviation
# ============================================

summary = df.groupby("habit")["weight"].agg(["mean", "std", "count"])

print(summary)

# ============================================
# Optional prettier output
# ============================================

print("\nSummary Statistics\n")
print(summary.round(3))

# ============================================
# PART (b)
# Conditions for two-sample t-test
# ============================================

# 1. Independence
print("\nCondition 1: Birth observations are assumed independent.")

# 2. Sample size
print("Condition 2: Both groups have large sample sizes.")

# 3. Nearly normal condition
print("Condition 3: With large samples, the CLT applies.")

# ============================================
# PART (c)
# Two-sample t-test
# ============================================

# Step 3: Separate groups

smoker = df[df["habit"] == "smoker"]["weight"]
nonsmoker = df[df["habit"] == "nonsmoker"]["weight"]

# ============================================
# Step 4: State hypotheses
# H0: mean weights are equal
# HA: mean weights differ
# ============================================

# ============================================
# Step 5: Conduct t-test
# equal_var=False performs Welch's t-test
# ============================================

t_stat, p_value = stats.ttest_ind(
    smoker,
    nonsmoker,
    equal_var=False
)

print("\nT-test Results")
print("t-statistic:", t_stat)
print("p-value:", p_value)

# ============================================
# Step 6: Degrees of freedom
# ============================================

n1 = len(smoker)
n2 = len(nonsmoker)

s1 = np.std(smoker, ddof=1)
s2 = np.std(nonsmoker, ddof=1)

dfree = (
    ((s1**2 / n1) + (s2**2 / n2))**2
) / (
    (((s1**2 / n1)**2) / (n1 - 1))
    +
    (((s2**2 / n2)**2) / (n2 - 1))
)

print("Degrees of freedom:", dfree)

# ============================================
# Step 7: Decision
# ============================================

alpha = 0.05

if p_value < alpha:
    print("\nReject H0")
    print("There is significant evidence")
    print("that mean birth weights differ")
    print("between smokers and nonsmokers.")
else:
    print("\nFail to reject H0")
    print("There is not enough evidence")
    print("to conclude that the mean")
    print("birth weights differ.")

# ============================================
# PART (d)
# Practical significance
# ============================================

mean_smoker = smoker.mean()
mean_nonsmoker = nonsmoker.mean()

difference = mean_smoker - mean_nonsmoker

print("\nMean smoker:", mean_smoker)
print("Mean nonsmoker:", mean_nonsmoker)
print("Difference:", difference)
