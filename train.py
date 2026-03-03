import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from model import NeuralNet
from utils import save_model, save_pickle, plot_and_save_metrics, save_confusion_and_report
from feature_selection import select_important_features
from sklearn.preprocessing import StandardScaler, LabelEncoder


SEED = 42
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 30

RESULT_DIR = "results"
MODEL_DIR = "models"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

set_seed()



def train_model(model, train_loader, test_loader, device, epochs=30, lr=0.001, save_path="best_model.pth"):

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    loss_history = []
    acc_history = []

    print("\nTraining started...\n")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)

            optimizer.zero_grad()
            out = model(Xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, pred = out.max(1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = correct / total

        loss_history.append(train_loss)
        acc_history.append(train_acc)

        # validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for Xb, yb in test_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                out = model(Xb)
                _, pred = out.max(1)
                correct += (pred == yb).sum().item()
                total += yb.size(0)

        val_acc = correct / total

        print(
            f"Epoch {epoch+1}/{epochs} - "
            f"Loss: {train_loss:.4f} - "
            f"Train Acc: {train_acc:.4f} - "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"Model improved and was saved to {save_path}")

    print("\nTraining finished!")
    return model, loss_history, acc_history


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    
    df = pd.read_csv("RT_IOT2022.csv")
    selected_features, X_train, X_test, y_train, y_test = \
        select_important_features(df, target_col="Attack_type", top_k=40)

    save_pickle(selected_features, os.path.join(MODEL_DIR, "selected_features.pkl"))

    
    scaler = StandardScaler()
    X_train_sel = scaler.fit_transform(X_train[selected_features])
    X_test_sel = scaler.transform(X_test[selected_features])

    save_pickle(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))


    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    save_pickle(le.classes_, os.path.join(MODEL_DIR, "label_classes.pkl"))

    X_train_t = torch.tensor(X_train_sel, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_sel, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_enc, dtype=torch.long)
    y_test_t = torch.tensor(y_test_enc, dtype=torch.long)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    test_dataset = TensorDataset(X_test_t, y_test_t)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


    num_features = X_train_sel.shape[1]
    num_classes = len(le.classes_)

    model = NeuralNet(num_features, num_classes, hidden_units=(128, 64), dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)


    model, loss_history, acc_history = train_model(
    model=model,
    train_loader=train_loader,
    test_loader=test_loader,
    device=device,
    epochs=EPOCHS,
    lr=0.001,
    save_path="best_model.pth"
)


    model_path = os.path.join(MODEL_DIR, "model.pth")
    save_model(model, model_path)
    print("Model saved to", model_path)


    model.eval()
    y_preds = []
    with torch.no_grad():
        for Xb, yb in test_loader:
            Xb = Xb.to(device)
            out = model(Xb)
            _, pred = out.max(1)
            y_preds.extend(pred.cpu().numpy())

    cm_path, report_path = save_confusion_and_report(
        y_test_enc, y_preds, labels=le.classes_, out_dir=RESULT_DIR
    )

    print("Confusion matrix saved to", cm_path)
    print("Classification report saved to", report_path)


    loss_png, acc_png = plot_and_save_metrics(loss_history, acc_history, out_dir=RESULT_DIR)
    print("Saved training loss to", loss_png)
    print("Saved training accuracy to", acc_png)

    print("\nAll done.")