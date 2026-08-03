"""
Blood Cell Classification Training
Transfer Learning with ResNet18 (PyTorch)
Classes: EOSINOPHIL, LYMPHOCYTE, MONOCYTE, NEUTROPHIL
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import time
import copy

# ============================================================
#  الإعدادات - عدّل المسارات حسب مكان الـ dataset عندك
# ============================================================
TRAIN_DIR = "images/TRAIN"
TEST_DIR = "images/TEST"

BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4    # helps prevent overfitting
DROPOUT_RATE = 0.4      # randomly turns off neurons during training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_SAVE_PATH = "wbc_classifier_resnet18.pth"


def main():
    print(f"🖥️  هنستخدم: {DEVICE}")

    # ------------------------------------------------------------
    #  Data Augmentation + Normalization
    # ------------------------------------------------------------
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ])

    test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ])

    # ------------------------------------------------------------
    #  Datasets & Dataloaders
    # ------------------------------------------------------------
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transforms)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=test_transforms)

    class_names = train_dataset.classes
    print(f"📋 الـ Classes: {class_names}")
    print(f"📷 عدد صور الـ Train: {len(train_dataset)}")
    print(f"📷 عدد صور الـ Test: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # ------------------------------------------------------------
    #  Model: ResNet18 pretrained + استبدال آخر طبقة
    # ------------------------------------------------------------
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(DROPOUT_RATE),
        nn.Linear(num_features, len(class_names))
    )
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    # ------------------------------------------------------------
    #  Training Loop
    # ------------------------------------------------------------
    best_acc = 0.0
    best_model_weights = copy.deepcopy(model.state_dict())

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()

        # ---- Train ----
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        train_loss = running_loss / len(train_dataset)
        train_acc = running_corrects.double() / len(train_dataset)

        # ---- Validation (على الـ TEST set) ----
        model.eval()
        val_loss = 0.0
        val_corrects = 0

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)

        val_loss = val_loss / len(test_dataset)
        val_acc = val_corrects.double() / len(test_dataset)

        scheduler.step()

        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"{elapsed:.1f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            best_model_weights = copy.deepcopy(model.state_dict())
            print(f"   ✅ أحسن نتيجة لحد دلوقتي! هنحفظها")

    # ------------------------------------------------------------
    #  حفظ أفضل موديل
    # ------------------------------------------------------------
    model.load_state_dict(best_model_weights)
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
    }, MODEL_SAVE_PATH)

    print(f"\n🎉 خلصنا! أفضل Val Accuracy: {best_acc:.4f}")
    print(f"الموديل اتحفظ في: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()