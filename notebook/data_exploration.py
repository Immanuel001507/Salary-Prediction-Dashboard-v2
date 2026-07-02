import pandas as pd

# Load dataset
df = pd.read_csv("data/Salary_Data.csv")

print("Original Shape:", df.shape)

# Remove rows with missing values
df = df.dropna()

# Standardize Education Level
df["Education Level"] = df["Education Level"].replace({
    "Bachelor's Degree": "Bachelor's",
    "Master's Degree": "Master's",
    "phD": "PhD"
})

print("\nCleaned Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nEducation Levels:")
print(df["Education Level"].unique())

print("\nGender Values:")
print(df["Gender"].unique())

print("\nUnique Job Titles:")
print(df["Job Title"].nunique())