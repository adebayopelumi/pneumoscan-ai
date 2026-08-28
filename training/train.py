import os
import json
import datetime
import torch
import torch.nn as nn
import numpy as np
from torchvision import models
from sklearn.metrics import f1_score

from training.dataset import get_dataloaders
from training.config import (
    MODEL_PATH, MODEL_DIR, METRICS_PATH,
    NUM_EPOCHS, LEARNING_RATE, NUM_CLASSES, IMAGE_SIZE,
)


def build_model():
    model = models.resnet18(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def class_weights(dataset, device):
    """Inverse-frequency weights so the 2.9:1 pneumonia/normal split does not
    bias the loss toward the majority class."""
    counts = np.bincount(dataset.targets, minlength=NUM_CLASSES)
    weights = counts.sum() / (NUM_CLASSES * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32, device=device), counts


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, _, classes = get_dataloaders()
    print(f"Classes: {classes}")

    weights, counts = class_weights(train_loader.dataset, device)
    print(f"Train counts: {dict(zip(classes, counts.tolist()))}")
    print(f"Class weights: {[round(w, 3) for w in weights.tolist()]}")

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    os.makedirs(MODEL_DIR, exist_ok=True)
    best_f1 = 0.0
    best_epoch = 0

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())

        # Binary F1 on the pneumonia class — same definition evaluate.py reports,
        # so the checkpoint metric and the test metric are comparable.
        val_f1 = f1_score(all_labels, all_preds, average="binary", pos_label=1)
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS} | Loss: {avg_loss:.4f} | Val F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch + 1
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  Saved best model (F1: {best_f1:.4f})")

        scheduler.step()

    val_size = len(val_loader.dataset)
    with open(METRICS_PATH, "w") as f:
        json.dump({
            "val_f1": round(best_f1, 4),
            "val_f1_average": "binary (pneumonia)",
            "val_size": val_size,
            "best_epoch": best_epoch,
            "epochs": NUM_EPOCHS,
            "image_size": IMAGE_SIZE,
            "classes": classes,
            "train_counts": dict(zip(classes, counts.tolist())),
            "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }, f, indent=2)

    print(f"\nTraining complete. Best Val F1: {best_f1:.4f} (epoch {best_epoch})")
    print(f"Model saved to {MODEL_PATH}")
    print(f"Metrics saved to {METRICS_PATH}")
    if val_size < 100:
        print(
            f"\nWarning: the validation set has only {val_size} images. "
            "Checkpoint selection and the reported F1 rest on very few samples — "
            "hold out a larger validation split from train/ for a trustworthy number."
        )


if __name__ == "__main__":
    train()
