import numpy as np
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
import os
# Page config
st.set_page_config("Multiple Linear Regression", layout="centered")

# Load CSS


def load_css(file):
    css_path = os.path.join(os.path.dirname(__file__), file)
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning("⚠️ style.css not found. Running without custom CSS.")

load_css("style.css")

# Title
st.markdown("""
<div>
    <h2>Multiple Linear Regression</h2>
    <h3>Predict Tip Amount based on Size and Total Bill</h3>
</div>
""", unsafe_allow_html=True)

# Load dataset
def load_data():
    return sns.load_dataset("tips")

df = load_data()

# Dataset preview
st.markdown('<div class="card">', unsafe_allow_html=True)
st.dataframe(df.head())
st.markdown('</div>', unsafe_allow_html=True)

# Prepare data
X = df[["size", "total_bill"]]
y = df["tip"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)

# Metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2score = r2_score(y_test, y_pred)

st.markdown(f"<h4>RMSE: {rmse:.2f}</h4>", unsafe_allow_html=True)
st.markdown(f"<h4>MSE: {mse:.2f}</h4>", unsafe_allow_html=True)
st.markdown(f"<h4>MAE: {mae:.2f}</h4>", unsafe_allow_html=True)
st.markdown(f"<h4>R² Score: {r2score:.2f}</h4>", unsafe_allow_html=True)

# Visualization
fig, ax = plt.subplots()
ax.scatter(df["total_bill"], df["tip"], alpha=0.6)
ax.set_xlabel("Total Bill")
ax.set_ylabel("Tip")
ax.set_title("Total Bill vs Tip")
st.pyplot(fig)

# Prediction input
st.markdown('<div class="card">', unsafe_allow_html=True)

bill = st.slider(
    "Select total bill ($)",
    float(df["total_bill"].min()),
    float(df["total_bill"].max()),
    30.0
)

size = st.slider(
    "Select table size",
    int(df["size"].min()),
    int(df["size"].max()),
    2
)

# Predict new value
input_data = scaler.transform([[size, bill]])
tip_pred = model.predict(input_data)[0]

st.markdown(
    f'<div class="prediction-box">Predicted Tip: ${tip_pred:.2f}</div>',
    unsafe_allow_html=True
)

st.markdown('</div>', unsafe_allow_html=True)



