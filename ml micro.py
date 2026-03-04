# ============================================
# 1️⃣ Import Libraries
# ============================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ============================================
# 2️⃣ Create Large Dataset
# ============================================
data = {
    'Age': [25, 30, 35, 40, 29, 32, 45, 28, 38,
            50, 27, 33, 41, 36, 31, 48, 26, 39],

    'Salary': [50000, 60000, 65000, 70000, 62000, 61000,
               75000, 54000, 68000, 80000, 52000, 63000,
               72000, 66000, 59000, 77000, 51000, 70000],

    'Department': ['HR', 'IT', 'Finance', 'IT', 'HR', 'Finance', 'IT',
                   'Marketing', 'HR', 'Finance', 'IT', 'Marketing',
                   'HR', 'Finance', 'IT', 'HR', 'Marketing', 'Finance'],

    'Experience': [2, 5, 7, 10, 4, 6, 15, 3, 8,
                   20, 2, 5, 12, 9, 4, 18, 1, 11]
}

df = pd.DataFrame(data)

# ============================================
# 3️⃣ Select Specific Subset (IT Department)
# ============================================
df_it = df[df['Department'] == 'IT']

print("IT Department Data:")
print(df_it)

# ============================================
# 4️⃣ Define Feature and Target
# ============================================
X = df_it[['Experience']]   # Input
y = df_it['Salary']         # Output

# ============================================
# 5️⃣ Split Data
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================
# 6️⃣ Train Linear Regression Model
# ============================================
model = LinearRegression()
model.fit(X_train, y_train)

# ============================================
# 7️⃣ Predict Salary
# ============================================
y_pred = model.predict(X_test)

# ============================================
# 8️⃣ Model Evaluation
# ============================================
print("\nModel Results:")
print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_[0])
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# ============================================
# 9️⃣ Visualization
# ============================================
plt.scatter(X, y)
plt.plot(X, model.predict(X), color='red')
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.title("Salary Prediction (IT Department)")
plt.show()

# ============================================
# 🔟 Predict New Salary
# ============================================
new_exp = np.array([[6]])  # 6 years experience
predicted_salary = model.predict(new_exp)
print("Predicted Salary for 6 years experience:", predicted_salary[0])

# detailed explanation
'''🔹 Columns in Dataset:

Age

Shows the age of employees.

Salary

Shows the yearly salary of employees.

This is the target variable (what we want to predict).

Department

Shows which department the employee works in (HR, IT, Finance, Marketing).

You selected only IT department data for analysis.

Experience

Shows how many years of work experience an employee has.

This is the input feature used to predict salary.

🔹 Type of Dataset

Structured dataset (tabular format)

Small sample dataset

Numerical + Categorical data

⚙️ Basic Techniques Used in the Code
1️⃣ Data Creation

Created dataset using dictionary

Converted into Pandas DataFrame

2️⃣ Data Filtering

Selected only IT department employees

This is called data subsetting

3️⃣ Feature Selection

Selected only one input feature:

Experience

Selected output:

Salary

4️⃣ Train-Test Split

Divided data into:

80% Training data

20% Testing data

This helps check model performance

5️⃣ Linear Regression

Used Linear Regression algorithm

It finds a straight-line relationship between:

Experience → Salary

6️⃣ Model Training

Model learns from training data using:
model.fit()

7️⃣ Prediction

Predicted salary for:

Test data

New employee with 6 years experience

8️⃣ Model Evaluation

Used:

Intercept

Coefficient

Mean Squared Error (MSE)

R² Score

These help check how accurate the model is.

9️⃣ Data Visualization

Used scatter plot

Drew regression line

Helps visually understand the relationship'''