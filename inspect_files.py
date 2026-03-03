import joblib
import torch

print("\n--- selected_features.pkl ---")
features = joblib.load("selected_features.pkl")
print(features)

print("\n--- scaler.pkl ---")
scaler = joblib.load("scaler.pkl")
print("Mean:", scaler.mean_)
print("Scale:", scaler.scale_)

print("\n--- label_encoder.pkl ---")
encoder = joblib.load("label_encoder.pkl")
print("Classes:", encoder.classes_)

print("\n--- best_model.pth ---")
model_data = torch.load("best_model.pth", map_location="cpu")

print("Tipul obiectului:", type(model_data))

if isinstance(model_data, dict):
    print("Cheile existente în fișier:")
    for key in model_data.keys():
        print(" -", key)
else:
    print("Nu este dict. Probabil ai salvat direct modelul.")