# =========================================
# Question 2 - interest_rate distribution
# =========================================

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
loan50 = pd.read_csv("loan50.csv")

# -----------------------------------------
# (a) Summary statistics
# -----------------------------------------

# Calculate statistics
mean_ir = loan50["interest_rate"].mean()
median_ir = loan50["interest_rate"].median()
std_ir = loan50["interest_rate"].std()

# Quartiles and IQR
Q1 = loan50["interest_rate"].quantile(0.25)
Q3 = loan50["interest_rate"].quantile(0.75)
IQR = Q3 - Q1

# Create summary table
summary_table = pd.DataFrame({
    "Statistic": ["Mean", "Median", "Standard Deviation", "IQR"],
    "Value": [mean_ir, median_ir, std_ir, IQR]
})

print("\nSummary Statistics for interest_rate:\n")
print(summary_table)

# -----------------------------------------
# (b) Histogram
# -----------------------------------------

plt.hist(loan50["interest_rate"], bins=10)

plt.xlabel("Interest Rate")
plt.ylabel("Frequency")
plt.title("Histogram of Interest Rate")

plt.show()

# -----------------------------------------
# Shape interpretation
# -----------------------------------------

print("\nDistribution Description:")
print("Examine the histogram to determine whether the distribution is symmetric,")
print("left-skewed, right-skewed, unimodal, or multimodal.")
print("Also check for unusual observations or outliers.")

# -----------------------------------------
# (c) Appropriate measure of centre
# -----------------------------------------

print("\nMeasure of Centre:")
print("If the distribution is skewed or contains outliers, the median is more appropriate.")
print("If the distribution is symmetric without outliers, the mean is appropriate.")
