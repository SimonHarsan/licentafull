import torch
import pandas as pd
import numpy as np
import joblib
import json

from model import NeuralNet



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = NeuralNet(num_features=40, num_classes=None) 
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.to(device)
model.eval()

scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

num_classes = len(label_encoder.classes_)

print(f"Loaded model with {num_classes} classes.")



def ensure_feature_vector(data, selected_features):
    """
    data: can be dict, json string, pandas row, list, or numpy array
    selected_features: list of selected feature names (your top 40)

    Returns a pandas DataFrame with 1 row.
    """

    
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except:
            pass

    
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    
    elif isinstance(data, (list, np.ndarray)):
        df = pd.DataFrame([data], columns=selected_features)
    
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise ValueError("Unsupported input format for prediction.")

    
    for col in selected_features:
        if col not in df.columns:
            df[col] = 0  

    
    df = df[selected_features]

    return df



def predict(data, selected_features):
    """
    data: dict, json, list, array, or 1-row DataFrame
    selected_features: list of features from feature_selection.py
    """
    df = ensure_feature_vector(data, selected_features)

    
    scaled = scaler.transform(df)

    
    tensor = torch.tensor(scaled, dtype=torch.float32).to(device)

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_idx = torch.argmax(probabilities, dim=1).item()

    predicted_label = label_encoder.inverse_transform([predicted_idx])[0]
    probabilities = probabilities.cpu().numpy()[0]

    return {
        "predicted_class": predicted_label,
        "probabilities": {
            label: float(probabilities[i])
            for i, label in enumerate(label_encoder.classes_)
        }
    }



if __name__ == "__main__":

    
    import joblib
    selected_features = joblib.load("selected_features.pkl")

    test_data = {
        "flow_duration": 12000,
        "tot_fwd_pkts": 10,
        "tot_bwd_pkts": 14,
        
    }

    result = predict(test_data, selected_features)
    print(json.dumps(result, indent=4))