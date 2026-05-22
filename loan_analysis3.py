# =========================================
# Question 3 - homeownership variable
# =========================================

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
loan50 = pd.read_csv("loan50.csv")

# -----------------------------------------
# (a) Frequency table
# -----------------------------------------

print("\nFrequency Table for homeownership:\n")

freq_table = loan50["homeownership"].value_counts()

print(freq_table)

# -----------------------------------------
# Bar chart
# -----------------------------------------

plt.bar(freq_table.index, freq_table.values)

plt.xlabel("Homeownership")
plt.ylabel("Frequency")
plt.title("Distribution of Homeownership")

plt.show()

# -----------------------------------------
# (b) Side-by-side box plot
# -----------------------------------------
# =========================================
# Side-by-side box plot:
# interest_rate grouped by homeownership
# =========================================

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
loan50 = pd.read_csv("loan50.csv")

# Create box plot
plt.figure(figsize=(8,6))

loan50.boxplot(column="interest_rate",
               by="homeownership")

# Labels and title
plt.title("Interest Rate by Homeownership")
plt.suptitle("")   # Removes automatic extra title
plt.xlabel("Homeownership")
plt.ylabel("Interest Rate")

# Show plot
plt.show()

# -----------------------------------------
# Comment on differences
# -----------------------------------------

print("\nComment:")
print("Compare the median interest rates across the three groups.")
print("Look at the spread (variability) shown by the size of each box.")
print("Check for outliers, which appear as individual points.")
print("Groups with higher medians tend to have higher interest rates.")
print("Larger boxes or whiskers indicate greater variation in interest rates.")

# -----------------------------------------
# Interpretation for part (b)
# -----------------------------------------

print("\nComment on the boxplot:")
print("Compare the medians, spread, and possible outliers")
print("for rent, mortgage, and own groups.")
print("Groups with higher medians generally have higher interest rates.")
print("Wider boxes indicate more variability in interest rates.")

# -----------------------------------------
# (c) Difference between bar chart and histogram
# -----------------------------------------

print("\nDifference between Bar Chart and Histogram:")

print("\nBar Chart:")
print("- Used for categorical variables.")
print("- Bars are separated by spaces.")
print("- Shows frequencies of categories.")

print("\nHistogram:")
print("- Used for numerical variables.")
print("- Bars touch each other because values are continuous.")
print("- Shows the distribution of numerical data.")
