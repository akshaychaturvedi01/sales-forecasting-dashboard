import numpy as np
from sklearn.linear_model import LinearRegression

# Historical monthly sales
sales = [100, 120, 115, 140, 155, 170]

# Month numbers
X = np.arange(1, len(sales) + 1).reshape(-1, 1)
y = sales

# Train the model
model = LinearRegression()
model.fit(X, y)

# Predict next month
next_month = [[len(sales) + 1]]
prediction = model.predict(next_month)

print("Predicted sales:", round(prediction[0], 2))