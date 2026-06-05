import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# ======================================
# PAGE CONFIG
# ======================================
st.set_page_config(
    page_title="Diabetes Clustering (GMM)",
    page_icon="🩺",
    layout="wide"
)

# ======================================
# LOAD CSS
# ======================================
def load_css(file_name):
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass  # Quietly bypass if style.css isn't configured yet

load_css("style.css")

# ======================================
# LOAD DATA (DIABETES DATASET)
# ======================================
# Points directly to the data folder in your structure
df = pd.read_csv("data/diabetes.csv")

# ======================================
# PREPARE FEATURES
# ======================================
if "Outcome" in df.columns:
    X = df.drop("Outcome", axis=1)
else:
    X = df.copy()

# ======================================
# LOAD MODEL & SCALER
# ======================================
model = joblib.load("models/gmm.pkl")
scaler = joblib.load("models/scaler.pkl")

X_scaled = scaler.transform(X)

# Extract cluster data and prediction probabilities
labels = model.predict(X_scaled)
probabilities = model.predict_proba(X_scaled)
max_confidences = np.max(probabilities, axis=1)

n_clusters_ = model.n_components

# Add metrics to a temporary dataframe for visual rendering
df_clustered = df.copy()
df_clustered["Cluster"] = labels
df_clustered["Assignment_Confidence"] = max_confidences

# ======================================
# EVALUATION METRICS
# ======================================
sil_score = silhouette_score(X_scaled, labels)
bic_score = model.bic(X_scaled)

# ======================================
# HEADER UI
# ======================================
st.markdown("""
<div class="main-header">
<h1>🩺 Diabetes Clustering Dashboard (GMM)</h1>
<p>Gaussian Mixture Model Probabilistic Clustering on Diabetes Dataset</p>
</div>
""", unsafe_allow_html=True)

# ======================================
# SIDEBAR MODEL CONFIG INFO
# ======================================
st.sidebar.title("⚙️ Model Info")
st.sidebar.write("Using Pretrained Gaussian Mixture Model")
st.sidebar.write(f"**Number of Clusters ($K$):** {n_clusters_}")
st.sidebar.write(f"**Covariance Strategy:** {model.covariance_type}")

# ======================================
# SIDEBAR NEW PATIENT ALLOCATION
# ======================================
st.sidebar.title("📊 Allocate New Patient")

feature_inputs = []
for col in X.columns:
    value = st.sidebar.slider(
        col,
        float(df[col].min()),
        float(df[col].max()),
        float(df[col].mean())
    )
    feature_inputs.append(value)

if st.sidebar.button("Find Patient Cluster"):
    input_data = np.array([feature_inputs])
    input_scaled = scaler.transform(input_data)
    
    # GMM predictions natively support soft clustering assignments
    assigned_cluster = model.predict(input_scaled)[0]
    cluster_probabilities = model.predict_proba(input_scaled)[0]
    confidence = cluster_probabilities[assigned_cluster] * 100

    st.sidebar.markdown(
        f"""
        <div class="prediction-box">
        Assigned Patient Group
        <br>
        <h1>Cluster {assigned_cluster}</h1>
        <small>Confidence Score: {confidence:.2f}%</small>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Progress bar split breakdown for soft cluster boundaries
    st.sidebar.write("### Probability Breakdown:")
    for i, p in enumerate(cluster_probabilities):
        st.sidebar.progress(float(p), text=f"Cluster {i}: {p*100:.1f}%")

# ======================================
# MAIN DASHBOARD SUMMARY CARDS
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📊 Cluster Summary Metrics")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Patients Records", df.shape[0])
c2.metric("Gaussian Distributions (K)", n_clusters_)
c3.metric("BIC Score (Lower is better)", f"{bic_score:.1f}")
c4.metric("Silhouette Score", f"{sil_score:.3f}")
st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# DATA PREVIEW TABLE
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📋 Dataset Preview (With GMM Cluster Labels)")
st.dataframe(df_clustered.head(10))
st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# DATASET CORRELATIONS
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("🔥 Feature Correlation Heatmap")
fig, ax = plt.subplots(figsize=(10, 4))
sns.heatmap(X.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# PATIENTS PER COMPONENT BAR CHART
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📈 Patient Volume per Gaussian Distribution")
fig, ax = plt.subplots(figsize=(8, 4))
sns.countplot(x=df_clustered["Cluster"], palette="plasma", ax=ax)
ax.set_xlabel("Cluster ID")
ax.set_ylabel("Patient Count")
st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# 2D PCA GRAPH DISPLAY
# ======================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📉 2D PCA Projection of Mixture Clusters")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

fig, ax = plt.subplots(figsize=(8, 5))
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="plasma", alpha=0.7, edgecolors='k')
legend1 = ax.legend(*scatter.legend_elements(), title="Gaussian Clusters")
ax.add_artist(legend1)
ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
plt.grid(True, alpha=0.2)

st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)