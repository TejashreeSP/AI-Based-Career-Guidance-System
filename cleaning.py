import pandas as pd

# Load dirty data
df = pd.read_csv("jobs.csv", on_bad_lines='skip')

print("Before Cleaning:")
print(df)

# Remove rows where job_role is missing
df = df.dropna(subset=["job_role"])

# Fill missing skills
df["skills"] = df["skills"].fillna("unknown")

# Remove duplicates
df = df.drop_duplicates()

print("\nAfter Cleaning:")
print(df)


df.to_csv("jobs_clean.csv", index=False)

print("\nCleaned data saved as jobs_clean.csv")