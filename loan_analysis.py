
# 1.A
import pandas as pd

# Load dataset
loan50 = pd.read_csv("loan50.csv")

# First 5 rows
print(loan50.head())

# Shape of dataset
print("\nDataset shape:")
print(loan50.shape)

# Observations and variables
print("\nNumber of observations:", loan50.shape[0])
print("Number of variables:", loan50.shape[1])

# Dataset information
print("\nDataset info:")
print(loan50.info())

# Variable classifications
print("\nVariable classifications:")
print("loan_amount -> Numerical (continuous)")
print("interest_rate -> Numerical (continuous)")
print("term -> Numerical (discrete)")
print("grade -> Categorical (ordinal)")
print("state -> Categorical (nominal)")
print("homeownership -> Categorical (nominal)")

# Population and study type
print("\nPopulation of interest:")
print("All Lending Club loans/borrowers from which the sample was taken.")

print("\nStudy type:")
print("This is an observational study because no variables were manipulated.")

#1.b
import pandas as pd

# Load the dataset
loan50 = pd.read_csv("loan50.csv")

# Classify variables
print("Variable Classifications:\n")

print("loan_amount  -> Numerical (continuous)")
print("interest_rate -> Numerical (continuous)")
print("term         -> Numerical (discrete)")
print("grade        -> Categorical (ordinal)")
print("state        -> Categorical (nominal)")
print("homeownership -> Categorical (nominal)")


#1.c

# Population of interest
print("Population of interest:")
print("The population of interest is all Lending Club loans or borrowers from which the sample of 50 loans was selected.")

# Study type
print("\nStudy type:")
print("This dataset is likely from an observational study because the data was collected without manipulating variables or assigning treatments.")
print("Researchers simply recorded information about existing loans and borrower characteristics.")
