import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Set the title of the app
st.title("Linear Regression Explained")

# Add a description of the app
st.markdown("""
This app demonstrates the principles of linear regression.
You can adjust the parameters below to see how they affect the model.
""")

# Sidebar for user inputs
st.sidebar.header("Model Parameters")

# Slider for the number of data points
n_points = st.sidebar.slider("Number of data points:", 50, 500, 100)

# Slider for the noise level
noise_level = st.sidebar.slider("Noise level:", 0.0, 1.0, 0.2)

# Generate synthetic data
X = np.linspace(0, 10, n_points).reshape(-1, 1)
noise = np.random.normal(0, noise_level * 10, n_points).reshape(-1, 1)
y = (2 * X + 5 + noise).ravel()  # True relationship: y = 2x + 5

# Create a DataFrame for easier handling
df = pd.DataFrame({'X': X.ravel(), 'y': y})

# Perform linear regression
model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)

# Display the model parameters
st.sidebar.markdown("### Model Results")
st.sidebar.write(f"Intercept: {model.intercept_:.2f}")
st.sidebar.write(f"Slope: {model.coef_[0]:.2f}")

# Plot the results
fig, ax = plt.subplots()
ax.scatter(X, y, label="Data points")
ax.plot(X, y_pred, color='red', linewidth=2, label="Regression line")
ax.set_xlabel("X")
ax.set_ylabel("y")
ax.set_title("Linear Regression")
ax.legend()

# Display the plot in Streamlit
st.pyplot(fig)

st.markdown("""
### How it Works
1.  **Data Generation**: The app creates synthetic data based on a true linear relationship (`y = 2x + 5`) and adds random noise that you control with the "Noise level" slider.
2.  **Model Fitting**: A linear regression model is fitted to this data to find the best-fit line.
3.  **Visualization**: The original data points are plotted along with the regression line calculated by the model.
""")
