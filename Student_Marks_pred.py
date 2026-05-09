import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

df = pd.read_csv("Students.csv")
x = df[["gaming_hours","study_hours","sleep_hours","attendance","social_activity"]]
y = df[["grades"]]

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.4, random_state=42) # splitting data to test and train
model = LinearRegression()
# dtmodel = DecisionTreeRegressor(max_depth=4, random_state=42)

model.fit(x_train, y_train)  # train using Linear Regression
# dtmodel.fit(x_train, y_train)  # train using Decision Tree

grade_pred = model.predict(x_test)  # predicted through Linear Regression
# grade_pred_dt = dtmodel.predict(x_test)  # predicted through Decision tree
print(grade_pred)
# print(grade_pred_dt)

mae = mean_absolute_error(y_test, grade_pred)  # Mean Absolute Error
mse = mean_squared_error(y_test, grade_pred)  # Mean Squared Error
rmse = np.sqrt(mse)  # Root Mean Squared Error
print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))

# maedt = mean_absolute_error(y_test, grade_pred_dt)  # Mean Absolute Error
# msedt = mean_squared_error(y_test, grade_pred_dt)  # Mean Squared Error
# rmsedt = np.sqrt(msedt)  # Root Mean Squared Error
# print("Mean Absolute Error:", round(maedt, 2))
# print("Mean Squared Error:", round(msedt, 2))
# print("Root Mean Squared Error:", round(rmsedt, 2))

model_accuracy = round(r2_score(y_test, grade_pred), 4) # r^2 Score for LR
print("R² Score:", model_accuracy)

# model_accuracy_dt = round(r2_score(y_test, grade_pred_dt), 4) # r^2 Score for DT
# print("R² Score:", model_accuracy_dt)

plt.figure(figsize = (10,6))
plt.scatter(y_test, grade_pred, color = "blue")
plt.plot(y_test, y_test, color = "red", label = "Regression Line")
plt.xlabel("Grades")
plt.ylabel("Predicted Grades")
plt.title("Actual Grades vs Predicted Grades using Linear Regression")
plt.grid(True)
plt.show()

# plt.figure(figsize = (10,6))
# plt.scatter(y_test, grade_pred_dt, color = "blue")
# plt.plot(y_test, y_test, color = "red", label = "Regression Line")
# plt.xlabel("Grades")
# plt.ylabel("Predicted Grades")
# plt.title("Actual Grades vs Predicted Grades using Decision Tree")
# plt.grid(True)
# plt.show()
