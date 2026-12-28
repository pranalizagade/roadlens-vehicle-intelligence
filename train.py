
"""Vehicle Vision Intelligence - Residual CNN Training Pipeline.

Custom vehicle crop classifier trained from scratch.
No pretrained backbone.
"""

import argparse
import copy
import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from dataset import COCEDataset


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ANNOTATION_FILE = "data/vehicle_dataset/annotations/vehicles_coco.json"
IMAGE_DIR = "data/vehicle_dataset/images"
LOG_DIR = "runs/vehicle_cnn"

CHECKPOINT_DIR = Path("checkpoints")


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# IMAGE-LEVEL TRAIN / VALIDATION SPLIT
# --------------------------------------------------

def create_image_split(coco, validation_ratio=0.2):

    annotations_by_image = defaultdict(list)

    for annotation in coco["annotations"]:
        annotations_by_image[annotation["image_id"]].append(
            annotation["category_id"]
        )

    class_to_images = defaultdict(list)

    for image in coco["images"]:

        image_id = image["id"]
        labels = annotations_by_image.get(image_id, [])

        if not labels:
            continue

        majority_class = max(set(labels), key=labels.count)
        class_to_images[majority_class].append(image_id)

    rng = random.Random(42)

    train_ids = []
    val_ids = []

    for category_id, image_ids in sorted(class_to_images.items()):

        image_ids = image_ids.copy()
        rng.shuffle(image_ids)

        if len(image_ids) < 2:
            train_ids.extend(image_ids)
            continue

        val_count = max(
            1,
            int(round(len(image_ids) * validation_ratio))
        )

        val_count = min(val_count, len(image_ids) - 1)

        val_ids.extend(image_ids[:val_count])
        train_ids.extend(image_ids[val_count:])

    if not train_ids or not val_ids:
        raise ValueError("Could not create train/validation split.")

    if set(train_ids) & set(val_ids):
        raise ValueError("Data leakage detected: image IDs overlap.")

    return set(train_ids), set(val_ids)


# --------------------------------------------------
# RESIDUAL CNN BLOCK
# --------------------------------------------------

class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:

            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

        else:
            self.shortcut = nn.Identity()

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu(out)

        return out


# --------------------------------------------------
# CUSTOM RESIDUAL CNN
# --------------------------------------------------

class VehicleResNet(nn.Module):

    def __init__(self, num_classes=5):

        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(
                3, 32,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        self.layer1 = nn.Sequential(
            ResidualBlock(32, 32),
            ResidualBlock(32, 32)
        )

        self.layer2 = nn.Sequential(
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64)
        )

        self.layer3 = nn.Sequential(
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128)
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

        self._initialize_weights()

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):

        x = self.stem(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.pool(x)

        return self.classifier(x)


# --------------------------------------------------
# EVALUATION METRICS
# --------------------------------------------------

def calculate_metrics(confusion_matrix, class_names):

    total = confusion_matrix.sum()

    correct = np.trace(confusion_matrix)

    accuracy = float(correct / total) if total else 0.0

    per_class = {}

    for index, class_name in enumerate(class_names):

        tp = confusion_matrix[index, index]

        fp = confusion_matrix[:, index].sum() - tp
        fn = confusion_matrix[index, :].sum() - tp

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        per_class[class_name] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
            "support": int(confusion_matrix[index, :].sum())
        }

    macro_f1 = np.mean([
        values["f1_score"] for values in per_class.values()
    ])

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix.tolist()
    }


def evaluate_model(model, dataloader, device, num_classes):

    model.eval()

    confusion_matrix = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64
    )

    total_loss = 0.0
    total_samples = 0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for images, labels in dataloader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)

            for actual, predicted in zip(
                labels.cpu().numpy(),
                predictions.cpu().numpy()
            ):
                confusion_matrix[int(actual), int(predicted)] += 1

    average_loss = total_loss / total_samples

    metrics = calculate_metrics(
        confusion_matrix,
        dataloader.dataset.dataset.class_names
        if isinstance(dataloader.dataset, Subset)
        else []
    )

    return average_loss, metrics


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def main(epochs=20, batch_size=4):

    set_seed(42)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    Path("runs").mkdir(exist_ok=True)

    annotation_path = Path(ANNOTATION_FILE)

    if not annotation_path.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {ANNOTATION_FILE}"
        )

    with open(annotation_path, "r", encoding="utf-8") as file:
        coco = json.load(file)

    print("\nVEHICLE DATASET")
    print("-" * 50)
    print("Images:", len(coco["images"]))
    print("Annotations:", len(coco["annotations"]))

    categories = sorted(
        coco["categories"],
        key=lambda category: category["id"]
    )

    class_names = [category["name"] for category in categories]

    print("Classes:", class_names)

    # Image-level split.
    train_ids, val_ids = create_image_split(coco)

    print("\nIMAGE-LEVEL SPLIT")
    print("-" * 50)
    print("Training images:", len(train_ids))
    print("Validation images:", len(val_ids))
    print("Image overlap:", len(train_ids & val_ids))

    # Separate training and validation datasets.
    train_base = COCEDataset(
        annotation_file=ANNOTATION_FILE,
        image_dir=IMAGE_DIR,
        image_size=128,
        augment=True
    )

    val_base = COCEDataset(
        annotation_file=ANNOTATION_FILE,
        image_dir=IMAGE_DIR,
        image_size=128,
        augment=False
    )

    train_indices = [
        i for i, annotation in enumerate(train_base.items)
        if annotation["image_id"] in train_ids
    ]

    val_indices = [
        i for i, annotation in enumerate(val_base.items)
        if annotation["image_id"] in val_ids
    ]

    train_ds = Subset(train_base, train_indices)
    val_ds = Subset(val_base, val_indices)

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Training or validation dataset is empty.")

    print("\nTRAINING CONFIGURATION")
    print("-" * 50)
    print("Training crops:", len(train_ds))
    print("Validation crops:", len(val_ds))
    print("Classes:", len(class_names))
    print("Image size: 128 x 128")
    print("Architecture: Custom Residual CNN")
    print("Pretrained weights: None")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    model = VehicleResNet(
        num_classes=len(class_names)
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.05
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0005,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=3,
        factor=0.5
    )

    writer = SummaryWriter(LOG_DIR)

    best_loss = float("inf")
    best_accuracy = -1.0

    best_loss_state = None
    best_accuracy_state = None

    patience = 6
    stale_epochs = 0

    history = []

    class_mapping = {
        "class_names": class_names,
        "category_id_to_index": {
            str(category["id"]): index
            for index, category in enumerate(categories)
        }
    }

    with open(
        CHECKPOINT_DIR / "class_mapping.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(class_mapping, file, indent=4)

    # --------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------

    for epoch in range(epochs):

        model.train()

        train_total = 0.0
        train_correct = 0
        train_samples = 0

        for images, labels in train_dl:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            train_total += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            train_correct += (
                predictions == labels
            ).sum().item()

            train_samples += labels.size(0)

        train_loss = train_total / train_samples
        train_accuracy = train_correct / train_samples

        # Validation.
        model.eval()

        val_total = 0.0
        val_correct = 0
        val_samples = 0

        with torch.no_grad():

            for images, labels in val_dl:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                loss = criterion(outputs, labels)

                predictions = outputs.argmax(dim=1)

                val_total += loss.item() * labels.size(0)

                val_correct += (
                    predictions == labels
                ).sum().item()

                val_samples += labels.size(0)

        val_loss = val_total / val_samples
        val_accuracy = val_correct / val_samples

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        metrics = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "validation_loss": round(val_loss, 4),
            "train_accuracy": round(train_accuracy, 4),
            "validation_accuracy": round(val_accuracy, 4),
            "learning_rate": current_lr
        }

        history.append(metrics)

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/validation", val_loss, epoch)

        writer.add_scalar(
            "accuracy/train", train_accuracy, epoch
        )

        writer.add_scalar(
            "accuracy/validation", val_accuracy, epoch
        )

        writer.add_scalar(
            "learning_rate", current_lr, epoch
        )

        print(
            f"\nEpoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_accuracy:.3f} | "
            f"Val Acc: {val_accuracy:.3f} | "
            f"LR: {current_lr:.6f}"
        )

        # Save best validation-loss model.
        if val_loss < best_loss:

            best_loss = val_loss
            best_loss_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0

            torch.save(
                best_loss_state,
                "model.pt"
            )

            torch.save(
                best_loss_state,
                CHECKPOINT_DIR / "best_model.pt"
            )

            print("Best validation-loss model saved.")

        else:
            stale_epochs += 1

        # Save best validation-accuracy model.
        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy
            best_accuracy_state = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                best_accuracy_state,
                CHECKPOINT_DIR / "best_accuracy_model.pt"
            )

            print("Best validation-accuracy model saved.")

        if stale_epochs >= patience:

            print("\nEarly stopping triggered.")
            break

    # --------------------------------------------------
    # FINAL EVALUATION USING BEST-LOSS MODEL
    # --------------------------------------------------

    if best_loss_state is None:
        raise RuntimeError("No model checkpoint was saved.")

    model.load_state_dict(best_loss_state)

    model.eval()

    confusion_matrix = np.zeros(
        (len(class_names), len(class_names)),
        dtype=np.int64
    )

    with torch.no_grad():

        for images, labels in val_dl:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            for actual, predicted in zip(
                labels.cpu().numpy(),
                predictions.cpu().numpy()
            ):
                confusion_matrix[int(actual), int(predicted)] += 1

    evaluation = calculate_metrics(
        confusion_matrix,
        class_names
    )

    evaluation["checkpoint_used"] = "best_model.pt"
    evaluation["validation_loss"] = round(best_loss, 4)

    with open(
        "evaluation_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(evaluation, file, indent=4)

    # Save training history.
    with open(
        "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(history, file, indent=4)

    writer.close()

    print("\n" + "=" * 55)
    print("VEHICLE CNN TRAINING COMPLETED")
    print("=" * 55)

    print("Best validation loss:", round(best_loss, 4))
    print("Best validation accuracy:", round(best_accuracy, 4))
    print("Final best-loss model accuracy:", evaluation["accuracy"])
    print("Macro F1-score:", evaluation["macro_f1"])

    print("\nPER-CLASS RESULTS")

    for name, values in evaluation["per_class"].items():

        print(
            f"{name}: "
            f"Precision={values['precision']:.3f}, "
            f"Recall={values['recall']:.3f}, "
            f"F1={values['f1_score']:.3f}, "
            f"Support={values['support']}"
        )

    print("\nConfusion Matrix:")
    print(np.array(evaluation["confusion_matrix"]))

    print("\nSaved files:")
    print("- model.pt")
    print("- checkpoints/best_model.pt")
    print("- checkpoints/best_accuracy_model.pt")
    print("- checkpoints/class_mapping.json")
    print("- metrics.json")
    print("- evaluation_results.json")
    print("- TensorBoard logs:", LOG_DIR)

    print("=" * 55)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    args = parser.parse_args()

    main(
        epochs=args.epochs,
        batch_size=args.batch_size
    )
