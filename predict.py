import torch
import pandas as pd
import joblib
import numpy as np

from model import NeuralNet


# Paths
MODEL_PATH = "models/model.pth"
SCALER_PATH = "models/scaler.pkl"
FEATURES_PATH = "models/selected_features.pkl"
LABELS_PATH = "models/label_classes.pkl"
TEST_CSV = "data/test.csv"


# Load artifacts

scaler = joblib.load(SCALER_PATH)
selected_features = joblib.load(FEATURES_PATH)
class_names = joblib.load(LABELS_PATH)


# Load test data

df = pd.read_csv(TEST_CSV)

df = pd.get_dummies(df)



for col in selected_features:
    if col not in df.columns:
        df[col] = 0


X = df[selected_features]

# scale
X_scaled = scaler.transform(X.values)

# tensor
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)


# Load model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = NeuralNet(
    input_size=len(selected_features),
    num_classes=len(class_names)
).to(device)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()


# Prediction

with torch.no_grad():
    outputs = model(X_tensor.to(device))
    preds = torch.argmax(outputs, dim=1).cpu().numpy()

# convert numeric labels → string labels
predicted_labels = np.array(class_names)[preds]


# Save results

df["predicted_label"] = predicted_labels
df.to_csv("results/predictions.csv", index=False)

print("Predictions saved to results/predictions.csv")