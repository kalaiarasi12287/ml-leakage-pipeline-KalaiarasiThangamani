
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score

import matplotlib.pyplot as plt
import seaborn as sns

# Task 1
# ------
# Create a synthetic dataset with at least 50 records containing these features: 
#   area_sqft, 
#   num_bedrooms, 
#   age_years, and 
#   a target column price_lakhs. 
# 
# Build a multiple linear regression model using scikit-learn, 
# print the intercept and each feature's coefficient, and 
# display the first five actual vs. predicted values.

np.random.seed(42)

# Create 50 records
n = 50

data = pd.DataFrame({
    'area_sqft':np.random.randint(500,3000,n),
    'num_bedrooms':np.random.randint(1,5,n),
    'age_years':np.random.randint(0,30,n)
})

# create target column price_lakhs

data['price_lakhs'] = (
    data['area_sqft'] * 0.05 +
    data['num_bedrooms'] * 10 -
    data['age_years'] * 0.3 +
    np.random.randn(n) * 5
)

print(data.head())

# Define features and target

X = data[['area_sqft','num_bedrooms','age_years']]
y = data['price_lakhs']

# Split data

X_train , X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)


# Model train

model = LinearRegression()
model.fit(X_train,y_train)

# Print the intercept and each feature's coefficient

print(f"Intercept : {model.intercept_:.2f}")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature} : {coef:.2f}")

# Display Actual vs Predicted

y_pred = model.predict(X_test)

results = pd.DataFrame({
    'Actual' : y_test.values,
    'Predicted': y_pred
})

print(results.head())

# ---------------------------------------------------------------------------------

# Task 2
# ------
# Evaluate your model using 
#   MAE, 
#   RMSE, and 
#   R². 
# Print all three metrics. 
# Then write a comment in your code (2–3 lines) explaining what each metric value tells you about your model's performance.

# metrics
mae = mean_absolute_error(y_test,y_pred)
rmse = root_mean_squared_error(y_test,y_pred)
r2 = r2_score(y_test,y_pred)

print(f"MAE = {round(mae,2)}")
print(f"RMSE = {round(rmse,2)}")
print(f"R2 = {round(r2,2)}")


# MAE (Mean Absolute Error): Average absolute difference between actual and predicted prices.
# Lower MAE means predictions are closer to actual values.

# RMSE (Root Mean Squared Error): Penalizes larger errors more than MAE.
# Lower RMSE indicates fewer large prediction errors.

# R² (R-squared): Represents how well the model explains the variance in data.
# Value close to 1 means the model fits the data very well.

# ---------------------------------------------------------------------------------

# Task 3
# ------
# Compute the residuals for all predictions. 
# Plot a histogram of residuals using Matplotlib. 
# Add a title and axis labels. 
# Below the plot, write a markdown cell (or a comment) explaining what a residual is and 
# what the shape of your histogram suggests about your model.


# Residuals = Actual - Predicted
residual = y_test - y_pred

# Plot histogram
sns.set_theme()
plt.hist(residual,bins=5)
plt.title("Residual Histogram")
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.savefig("output.residual_hist.png")
plt.show()