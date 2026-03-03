import torch
import pandas as pd
import joblib
from train import train_model
from feature_selection import select_important_features
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import TensorDataset, DataLoader
from model import NeuralNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

df = pd.read_csv("RT_IOT2022.csv")
print("Dataset loaded!")
print(df.head())

selected_features, X_train, X_test, y_train, y_test = select_important_features(
    df,
    target_col="Attack_type",
    top_k=40
)
joblib.dump(selected_features, "selected_features.pkl")
print(f"\nSelected top {len(selected_features)} features.")


scaler = StandardScaler()
X_train_sel = scaler.fit_transform(X_train[selected_features])
X_test_sel = scaler.transform(X_test[selected_features])


label_encoder = LabelEncoder()
y_train_enc = label_encoder.fit_transform(y_train)
y_test_enc = label_encoder.transform(y_test)


X_train_t = torch.tensor(X_train_sel, dtype=torch.float32)
X_test_t = torch.tensor(X_test_sel, dtype=torch.float32)
y_train_t = torch.tensor(y_train_enc, dtype=torch.long)
y_test_t = torch.tensor(y_test_enc, dtype=torch.long)


train_dataset = TensorDataset(X_train_t, y_train_t)
test_dataset = TensorDataset(X_test_t, y_test_t)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

num_features = X_train_sel.shape[1]
num_classes = len(label_encoder.classes_)

print("\nData ready for training!")
print(f"Num features entering model: {num_features}")
print(f"Num classes: {num_classes}")


model = NeuralNet(num_features, num_classes).to(device)

model = train_model(
    model=model,
    train_loader=train_loader,
    test_loader=test_loader,
    device=device,
    epochs=30,
    lr=0.001,
    save_path="best_model.pth"
)

print("\nTraining complete!")


joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")
print("Saved scaler and label encoder.")
print("All done!")