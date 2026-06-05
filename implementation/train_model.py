import os
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

# ======================================
# PATH CONFIGURATION
# ======================================
# Base directory pointing to your GMM project folder
BASE_DIR = r"C:\Users\dharm\Desktop\GMM"

DATA_PATH = r"C:\Users\dharm\Desktop\GMM\data\diabetes.csv"
MODEL_PATH = os.path.join(BASE_DIR, "models", "gmm.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

# ======================================
# LOAD DATA
# ======================================
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

# ======================================
# PREPARE FEATURES FOR CLUSTERING
# ======================================
# Drop the "Outcome" label column if it exists, as GMM is unsupervised
if "Outcome" in df.columns:
    X = df.drop("Outcome", axis=1)
else:
    X = df.copy()

# ======================================
# SCALING (Crucial for GMM)
# ======================================
# GMM calculates variance and distance metrics across features.
# Features with larger magnitudes will disproportionately skew the ellipsoids if unscaled.
print("Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ======================================
# GMM MODEL CONFIGURATION
# ======================================
# n_components: The number of clusters to look for (set to 3 for soft grouping)
# covariance_type: 'full' allows each cluster to take any elliptical shape
print("Initializing Gaussian Mixture Model...")
model = GaussianMixture(
    n_components=3, 
    covariance_type="full", 
    random_state=42
)

# ======================================
# TRAIN / FIT MODEL
# ======================================
print("Training GMM (Expectation-Maximization)...")
model.fit(X_scaled)

# ======================================
# SAVE MODEL & SCALER
# ======================================
# Create models directory if it doesn't exist by chance
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("\n" + "="*40)
print("GMM Model and Scaler Saved Successfully!")
print(f"-> Saved Model to: {MODEL_PATH}")
print(f"-> Saved Scaler to: {SCALER_PATH}")
print(f"-> Converged: {model.converged_}")
print(f"-> Number of iterations: {model.n_iter_}")
print("="*40)