import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -------------------------------
# App Title & Description
# -------------------------------
st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

st.title("🟢 Customer Segmentation Dashboard")
st.write(
    "This system uses **K-Means Clustering** to group customers based on their purchasing behavior and similarities."
)

# -------------------------------
# Upload Dataset
# -------------------------------
st.sidebar.header("📂 Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is None:
    st.info("Please upload a CSV file to proceed.")
    st.stop()

df = pd.read_csv(uploaded_file)

st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# -------------------------------
# Select Numerical Features
# -------------------------------
numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

st.sidebar.header("⚙️ Clustering Controls")

selected_features = st.sidebar.multiselect(
    "Select features for clustering (min 2)",
    numerical_columns,
    default=numerical_columns[:2]
)

if len(selected_features) < 2:
    st.warning("Please select at least **2 numerical features**.")
    st.stop()

# -------------------------------
# Select K
# -------------------------------
k = st.sidebar.slider("Number of Clusters (K)", min_value=2, max_value=10, value=3)

random_state = st.sidebar.number_input(
    "Random State (optional)", min_value=0, max_value=1000, value=42
)

run = st.sidebar.button("🟦 Run Clustering")

if not run:
    st.info("Adjust parameters and click **Run Clustering**.")
    st.stop()

# -------------------------------
# Data Scaling
# -------------------------------
X = df[selected_features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------
# K-Means Model
# -------------------------------
kmeans = KMeans(n_clusters=k, random_state=random_state)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# -------------------------------
# Visualization Feature Selection
# -------------------------------
st.subheader("📈 Cluster Visualization")

col1, col2 = st.columns(2)

with col1:
    x_axis = st.selectbox("X-axis Feature", selected_features)

with col2:
    y_axis = st.selectbox(
        "Y-axis Feature", [f for f in selected_features if f != x_axis]
    )

# -------------------------------
# Scatter Plot
# -------------------------------
fig, ax = plt.subplots(figsize=(8, 6))

sns.scatterplot(
    x=df[x_axis],
    y=df[y_axis],
    hue=df["Cluster"],
    palette="tab10",
    ax=ax
)

centers = scaler.inverse_transform(kmeans.cluster_centers_)

ax.scatter(
    centers[:, selected_features.index(x_axis)],
    centers[:, selected_features.index(y_axis)],
    s=250,
    c="black",
    marker="X",
    label="Cluster Centers"
)

ax.set_title("Customer Clusters")
ax.legend()
st.pyplot(fig)

# -------------------------------
# Cluster Summary
# -------------------------------
st.subheader("📋 Cluster Summary")

summary = df.groupby("Cluster")[selected_features].mean()
summary["Customer Count"] = df.groupby("Cluster").size()

st.dataframe(summary)

# -------------------------------
# Business Interpretation
# -------------------------------
st.subheader("💡 Business Interpretation")

for cluster_id in summary.index:
    st.write(
        f"🟢 **Cluster {cluster_id}**: Customers with similar purchasing patterns "
        f"across selected features. Suitable for targeted marketing strategies."
    )

# -------------------------------
# User Guidance
# -------------------------------
st.info(
    "📌 Customers in the same cluster exhibit similar purchasing behaviour and "
    "can be targeted with similar business strategies."
)
