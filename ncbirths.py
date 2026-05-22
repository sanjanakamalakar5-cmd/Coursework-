
import pandas as pd
import numpy as np
from scipy import stats


# Replace with your actual file name/path
df = pd.read_csv("ncbirths.csv")

# View first few rows
print(df.head())

df["premature"] = np.where(df["weeks"] < 37, 1, 0)

# Check counts
print(df["premature"].value_counts())

table = pd.crosstab(df["habit"], df["premature"])

print(table)

 # Proportion premature in each group
prop_table = table.div(table.sum(axis=1), axis=0)

print(prop_table)

print(prop_table[1])

# Number of premature births
x1 = table.loc["smoker", 1]
x2 = table.loc["nonsmoker", 1]

# Total births
n1 = table.loc["smoker"].sum()
n2 = table.loc["nonsmoker"].sum()

print(x1, n1)
print(x2, n2)

p1 = x1 / n1   # smokers
p2 = x2 / n2   # nonsmokers

print("Proportion smokers:", p1)
print("Proportion nonsmokers:", p2)

SE = np.sqrt((p1 * (1 - p1)) / n1 + (p2 * (1 - p2)) / n2)

print(SE)

z = stats.norm.ppf(0.975)

print(z)

diff = p1 - p2

lower = diff - z * SE
upper = diff + z * SE

print("Difference in proportions:", diff)
print("95% CI:", (lower, upper))


print(f"""
We are 95% confident that the true difference
in the proportion of premature births between
smokers and nonsmokers is between
{lower:.4f} and {upper:.4f}.
""")

p_pool = (x1 + x2) / (n1 + n2)

print(p_pool)

SE_pool = np.sqrt(
    p_pool * (1 - p_pool) * (1/n1 + 1/n2)
)

print(SE_pool)

z_stat = (p1 - p2) / SE_pool

print("Z-statistic:", z_stat)

p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

print("P-value:", p_value)


alpha = 0.05

if p_value < alpha:
    print("Reject H0")
    print("There is significant evidence that the")
    print("proportion of premature births differs")
    print("between smokers and nonsmokers.")
else:
    print("Fail to reject H0")
    print("There is not enough evidence to conclude")
    print("that the proportions differ.")
