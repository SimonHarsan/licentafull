import os
import pickle
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report


def save_pickle(obj, path):
    """Save any Python object to disk."""
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"[OK] Saved pickle → {path}")


def load_pickle(path):
    """Load a Python object from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)


def save_model(model, path):
    """Save model weights to .pth"""
    torch.save(model.state_dict(), path)
    print(f"[OK] Model saved → {path}")


def load_model(model, path, device="cpu"):
    """Load model weights into a provided model instance"""
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    print(f"[OK] Model loaded → {path}")
    return model



def plot_and_save_metrics(loss_history, acc_history, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)

    loss_path = os.path.join(out_dir, "training_loss.png")
    acc_path = os.path.join(out_dir, "training_accuracy.png")

    #  LOSS 
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history, label="Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.grid()
    plt.legend()
    plt.savefig(loss_path)
    plt.close()

    #  ACCURACY 
    plt.figure(figsize=(8, 5))
    plt.plot(acc_history, label="Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training Accuracy")
    plt.grid()
    plt.legend()
    plt.savefig(acc_path)
    plt.close()

    return loss_path, acc_path


def save_confusion_and_report(y_true, y_pred, labels, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    report_path = os.path.join(out_dir, "classification_report.txt")

    # Save confusion matrix plot
    plt.figure(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.savefig(cm_path)
    plt.close()

    # Save classification report
    report = classification_report(y_true, y_pred, target_names=labels)
    with open(report_path, "w") as f:
        f.write(report)

    print(f"[OK] Confusion matrix saved → {cm_path}")
    print(f"[OK] Classification report saved → {report_path}")

    return cm_path, report_path