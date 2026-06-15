# train.py
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
import numpy as np
import os

# -- Config --
DATA_DIR      = "chest_xray"
BATCH_SIZE    = 16
PHASE1_EPOCHS = 5
PHASE2_EPOCHS = 15
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOKE_TEST    = False

print(f"Training on: {DEVICE}")

# -- Transforms --
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.RandomResizedCrop(224, scale=(0.85, 1.15)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomAffine(degrees=0, shear=10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

val_test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# -- Datasets --
full_train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), train_transforms)
val_ds        = datasets.ImageFolder(os.path.join(DATA_DIR, "val"),   val_test_transforms)
test_ds       = datasets.ImageFolder(os.path.join(DATA_DIR, "test"),  val_test_transforms)

# -- Smoke Test vs Full Training --
if SMOKE_TEST:
    normal_idx    = [i for i, t in enumerate(full_train_ds.targets) if t == 0][:100]
    pneumonia_idx = [i for i, t in enumerate(full_train_ds.targets) if t == 1][:100]
    train_ds      = Subset(full_train_ds, normal_idx + pneumonia_idx)
    targets       = [full_train_ds.targets[i] for i in train_ds.indices]
    val_ds        = Subset(val_ds, range(min(16, len(val_ds))))
    PHASE1_EPOCHS = 2
    PHASE2_EPOCHS = 3
    print("SMOKE TEST MODE -- 200 samples (100 per class), 5 epochs total")
else:
    train_ds = full_train_ds
    targets  = full_train_ds.targets
    print("FULL TRAINING MODE")

print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

# -- Class Weights --
class_counts  = np.bincount(targets)
class_weights = torch.tensor(1.0 / class_counts, dtype=torch.float).to(DEVICE)
print(f"Class counts: {class_counts} | weights: {class_weights}")

# -- DataLoaders --
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# -- Model --
model = models.resnet50(weights="IMAGENET1K_V1")

for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Sequential(
    nn.Dropout(p=0.4),
    nn.Linear(model.fc.in_features, 2)
)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights)

# -- Phase 1: Train head only --
print("\n=== Phase 1: Training classification head ===")
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)

for epoch in range(PHASE1_EPOCHS):
    model.train()
    running_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"  Epoch {epoch+1}/{PHASE1_EPOCHS} | Loss: {running_loss/len(train_loader):.4f}")

# -- Phase 2: Fine-tune layer3 + layer4 --
print("\n=== Phase 2: Fine-tuning layer3 + layer4 ===")
for param in model.layer3.parameters():
    param.requires_grad = True
for param in model.layer4.parameters():
    param.requires_grad = True

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", patience=5, factor=0.5
)

best_val_loss    = float("inf")
patience_counter = 0
EARLY_STOP       = 10

for epoch in range(PHASE2_EPOCHS):
    model.train()
    running_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    model.eval()
    val_loss = 0
    correct  = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            out       = model(imgs)
            val_loss += criterion(out, labels).item()
            correct  += (out.argmax(1) == labels).sum().item()

    val_loss /= len(val_loader)
    val_acc   = correct / len(val_ds)
    scheduler.step(val_loss)

    print(f"  Epoch {epoch+1}/{PHASE2_EPOCHS} | "
          f"Train Loss: {running_loss/len(train_loader):.4f} | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    if val_loss < best_val_loss:
        best_val_loss    = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), "best_model.pth")
        print(f"  >> Saved best model (val_loss={best_val_loss:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOP:
            print("  Early stopping triggered.")
            break

print("\nTraining complete. Model saved to best_model.pth")