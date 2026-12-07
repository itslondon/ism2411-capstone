### AI Disclosure

#ChatGPT was used as a learning and support tool during this project to help explain Python concepts, troubleshoot errors, and improve code understanding. All code was reviewed, tested, and run by me. I am responsible for the final analysis, findings, and conclusions.
# ---- 1. Load -----------

import pandas as pd

df = pd.read_csv("data/capstone_hr.csv")

print(df.shape)
print(df.head())

df.info()

print(df.isnull().sum())
print(df.describe())

# The hire date column has 25 missing entries
# The location column has 107 missing entries
# Performance rating column has 402 missing entries
# The training_hours column has a maximum value of 9,999 despite the median being only 14, which indicates error in that column as well.


# ----- 2. Clean -----------

# Standardize column names
# The lowercase letters and underscores make the the column names easier to decipher and prevent naming inconsistencies in Python
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Standardize department names
# I want department to have a clear and consistent name like column names
# The spacing errors, spelling errors, and different capitalizations make things inconsistent, standardizing the department names will make it easier to analyze the data

df["department"] = df["department"].str.strip().str.title()

# Fix department name typos. 
# Employees belonging to the same department should be grouped under one consistent department name.
df["department"] = df["department"].replace(
    {"Customer Suport": "Customer Support", "Engneering": "Engineering"}
)

# Standardize job_level
# A consistent job_level name keeps peoples job levels from being treated as seperate categories.
df["job_level"] = df["job_level"].str.strip().str.lower().str.replace(" ", "_")

# Standardize location 
# Remove the inconsistent spacing and capitlization so employees are grouped under the correct location
df["location"] = df["location"].str.lower().str.replace(" ", "_")

# Standardize left_company
# The inconsistent spacing and capitalization in the left_company column can cause employees to be grouped incorrectly.
# Standardizing it ensures the consistent answer for the category is "Yes" or "No"
df["left_company"] = df["left_company"].str.strip().str.title()

# Convert hire_date into a proper date format 0000-00-00
# It currently contains multiple different entries "unknown", "pending", and 00/00/0000 is incorrectly formatted
# Convert invalid dates to NaT 
# "2025-15-01" is an invalid date and will be converted to NaT to prevent errors in analysis
df["hire_date"] = pd.to_datetime(df["hire_date"], errors="coerce")

# Fix annual_salary: strip "$" and "," from the annual_salary and convert to a float
# annual_salary is stored as a string instead of a float you have to remove the "$" and "," to convert it to a float for analysis
df["annual_salary"] = df["annual_salary"].str.replace("$", "", regex=False)
df["annual_salary"] = df["annual_salary"].str.replace(",", "", regex=False).astype(float)

# Fix last_raise: strip "$" and "," from the last_raise and convert to a float
# last_raise is stored as a string instead of a float you have to remove the "$" and "," to convert it to a float for analysis
# Keep the zero and negative last_raise values. There is no need to remove values because the goal is to establish the relationship between raises and employee turnover. If you delete values in the category that messes up the analysis. The zero and negative values are valid and should be kept in the dataset.
df["last_raise"] = df["last_raise"].str.replace("$", "", regex=False)
df["last_raise"] = df["last_raise"].str.replace(",", "", regex=False).astype(float)

# Fix training_hours
# 9,999 is an outlier in the training_hours column which has a median of 14. Keeping it would distort the average, so we replace it with a missing value.
# Replace invalid training hours with missing values
df["training_hours"] = df["training_hours"].replace(9999, pd.NA)

# Keep training_hours as a numeric column
df["training_hours"] = pd.to_numeric(df["training_hours"])

# Look into high training_hours values to see if they are valid or not.
# Employees with 100 or more training hours are likely to be outliers and should be investigated to see if they are valid or not.
# Instead of being deleted, they will be printed out to be investigated further.
# Replace invalid training hours with missing values
print("Training hours above 100:")
print(df[df["training_hours"] > 100])



# Remove duplicate employee records
# Each employee ID should be unique. However, there are repeats of employee IDs. Some employees have multiple records in the dataset. The duplicates will be removed.
df = df.drop_duplicates()
print("Clean shape:", df.shape)
# Identify employee IDs with multiple entries
duplicate_ids = df[df.duplicated(subset="employee_id", keep=False)]

print("Employee IDs with multiple entries:", duplicate_ids["employee_id"].nunique())


# Verify that each employee ID only appears once in the dataset
# Just double checking to make sure that their is only one type of employee ID in the dataset.
print("Duplicate employee IDs:", df["employee_id"].duplicated().sum())
print("\nDuplicate employee ID records:")
print(duplicate_ids.groupby("employee_id").size())
print("\nDescriptive stats (clean):")
print(df.describe())

#Check the cleaned dataset
print(df.info())
print(df.isnull().sum())
print(df.shape)



# ---- 3. Derived Columns -----------
# Research Question 1: Which departments and job levels lose the most people?
# I created a column called employee_status to identify which employees stayed or left
df["employee_status"] = df["left_company"].str.title()

# Research Question 2: Is there a relationship between employees' last raises and whether they leave?
# I created a column called raised_category to identify if there is a relationship between employees' last raises and whether they leave. The column categorizes employees into three groups: "No Raise", "Raise", and "Decrease in Pay"
# Research Question 2: Is there a relationship between employees' last raises and whether they leave?
# Categorize raises as positive or zero/negative
df["raise_category"] = "No Raise"
df.loc[df["last_raise"] > 0, "raise_category"] = "Raise"
df.loc[df["last_raise"] < 0, "raise_category"] = "Decrease in Pay"

# Research Question 3: Which department has the highest average annual salary?
# Categorize salaries into three groups rather than specific ranges such as $0-$50,000, $50,001-$100,000, and $100,001-$150,000. This will make it easier to analyze the data and identify which group has the highest annual salary later on in the analysis.
df["salary_category"] = pd.qcut(
    df["annual_salary"],
    3,
    labels=["Low Salary", "Mid Salary", "High Salary"]
)



# ---- 4. DESCRIPTIVE SUMMARY -----------

# Display descriptive statistics for the cleaned numerical columns.
# This shows the count, average, standard deviation, minimum, maximum, and quartiles.
print("\nDescriptive stats (clean):")
print(df[["annual_salary", "last_raise", "training_hours"]].describe())


# Research Question 1: Which departments and job levels lose the most people?

# Filter the dataset to include only employees who left the company.
# Group those employees by department to compare how many left from each department.
# Count the employee records in each department.
# Sort the results from the highest number of departures to the lowest.
print("\nEmployees who left by department:")
print(df[df["left_company"] == "Yes"].groupby("department")["employee_id"].count().sort_values(ascending=False))

# Filter the dataset to include only employees who left the company.
# Group those employees by job level to compare departures across job levels.
# Count the employee records in each job level.
# Sort the results from the highest number of departures to the lowest.
print("\nEmployees who left by job level:")
print(df[df["left_company"] == "Yes"].groupby("job_level")["employee_id"].count().sort_values(ascending=False))


# Research Question 2: Is there a relationship between employees' last raises and whether they leave?

# Group employees by their raise category (No Raise, Raise, or Decrease in Pay).
# Count how many employees in each raise category stayed or left the company.
print("\nEmployee turnover by raise category:")
print(df.groupby("raise_category")["left_company"].value_counts())

# Filter the dataset to include only employees who left the company.
# Group those employees by their respective raise categories and count their records.
# Divide those counts by the total number of employee records in each raise category.
# Multiply by 100 to convert the results into percentages.
# This helps compare the percentage of employees who left in each raise category.
print("\nTurnover percentage by raise category:")
print(df[df["left_company"] == "Yes"].groupby("raise_category")["employee_id"].count() / df.groupby("raise_category")["employee_id"].count() * 100)


# Research Question 3: Which department has the highest average annual salary, and how does salary differ across job levels?

# Group employees by department.
# It calculates the average annual salary for each department and sort the results from the highest average salary to the lowest.
print("\nAverage annual salary by department:")
print(df.groupby("department")["annual_salary"].mean().sort_values(ascending=False))

# Group employees by job level.
# It calculates the average annual salary for each job level.
print("\nAverage annual salary by job level:")
print(df.groupby("job_level")["annual_salary"].mean().sort_values(ascending=False))


# Additional data quality check

# Display employee IDs that appear in multiple records.
# Count how many records are associated with each repeated employee ID.
# These records are kept because they contain different information.
print("\nEmployee IDs with multiple entries:")
print(duplicate_ids.groupby("employee_id").size())



# ---- 5. Business Question 1 -----------
# [Research Question 1: Which departments and job levels lose the most people?]
# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Business Question: Which departments and job levels lose the most people?

# Count how many employees left in each department
# Filter the data to include only employees who left
# Group the employees by department and count their employee records
department_turnover = df[df["left_company"] == "Yes"].groupby("department")["employee_id"].count()

# Sort the departments from the highest number of departures to the lowest
department_turnover = department_turnover.sort_values(ascending=False)

import matplotlib.pyplot as plt
# Create a bar chart
department_turnover.plot(kind="bar")

# Add chart title
plt.title("Employee Turnover by Department")

# Label the x-axis
plt.xlabel("Department")

# Label the y-axis
plt.ylabel("Number of Employees Who Left")

# Adjust chart spacing
plt.tight_layout()

# Save chart
plt.savefig("charts/department_turnover.png", dpi=150, bbox_inches="tight")

# Display chart
plt.show()
# Finding: Customer Support had the highest number of employee departures, while Human Resources had the lowest.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Business Question: Is there a relationship between employees' last raises and whether they leave?

# Group employees by raise category and count how many left the company
employees_left = df[df["left_company"] == "Yes"].groupby("raise_category")["employee_id"].count()

# Count the total number of employee records in each raise category
total_employees = df.groupby("raise_category")["employee_id"].count()

# Calculate the percentage of employees who left in each raise category
# Divide the number who left by the total number in each category and multiply by 100
turnover_percentage = employees_left / total_employees * 100

# Sort the results from the highest turnover percentage to the lowest
turnover_percentage = turnover_percentage.sort_values(ascending=False)

# Display the turnover percentages
print("\nTurnover Percentage by Raise Category:")
print(turnover_percentage)


# Create a bar chart showing turnover percentage by raise category
turnover_percentage.plot(kind="bar")

# Add chart title
plt.title("Employee Turnover Rate by Raise Category")

# Label the x-axis
plt.xlabel("Raise Category")

# Label the y-axis
plt.ylabel("Employees Who Left (%)")

# Adjust chart spacing
plt.tight_layout()

# Save chart inside the charts folder
plt.savefig("charts/turnover_by_raise_category.png", dpi=150, bbox_inches="tight")

# Display the chart
plt.show()

# Finding: Employees with no raise had the highest turnover percentage, while employees with decrease in pay had the lowest.


# ── RESEARCH QUESTION 3: SALARY ANALYSIS ──────────────────────
# Business Question: Which department has the highest average annual salary?
# Calculate average annual salary by department
department_salary = df.groupby("department")["annual_salary"].mean()

print("\nAverage Annual Salary by Department:")
print(department_salary.sort_values(ascending=False))


# ── CHART: AVERAGE SALARY BY DEPARTMENT ───────────────────────

plt.barh(department_salary.index, department_salary.values)

plt.title("Average Annual Salary by Department")
plt.xlabel("Average Annual Salary ($)")
plt.ylabel("Department")

plt.tight_layout()
plt.savefig("charts/average_salary_by_department.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Finding: Engineering had the highest average annual salary among departments,
# while Customer Support had the lowest. 


#---- 8. Save Clean Data ----------
df.to_csv("clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
