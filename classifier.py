from pathlib import Path
import copy
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import EfficientNet_B0_Weights

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


# Change this to the folder containing train/, validation/, and test/.
data = Path("data/processed/split_all")

# Where the best trained model will be saved.
model_path = Path("outputs/best_classifier.pth")

# The folder name for your glassy-winged sharpshooter class.
gwss = "gwss"

batch = 10
epochs = 3
learning_rate = 0.0001
random_seed = 42

# Start with 0 for compatibility across operating systems.
workers = 0


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_data_loaders():
    # These normalization values match the ImageNet-pretrained weights.
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    # Augmentation is applied only to training images.
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    # Validation and test images are processed consistently.
    eval_transform = EfficientNet_B0_Weights.DEFAULT.transforms()

    split_paths = {
        "train": data / "train",
        "validation": data / "validation",
        "test": data / "test",
    }

    for split_name, path in split_paths.items():
        if not path.is_dir():
            raise FileNotFoundError(
                f"Could not find the {split_name} folder: {path.resolve()}"
            )

    image_datasets = {
        "train": datasets.ImageFolder(
            root=split_paths["train"],
            transform=train_transform,
        ),
        "validation": datasets.ImageFolder(
            root=split_paths["validation"],
            transform=eval_transform,
        ),
        "test": datasets.ImageFolder(
            root=split_paths["test"],
            transform=eval_transform,
        ),
    }

    # Make sure each class has the same numeric label in every split.
    train_mapping = image_datasets["train"].class_to_idx

    for split_name in ("validation", "test"):
        split_mapping = image_datasets[split_name].class_to_idx

        if split_mapping != train_mapping:
            raise ValueError(
                f"Class folders in {split_name}/ do not match train/.\n"
                f"Train classes: {list(train_mapping.keys())}\n"
                f"{split_name.capitalize()} classes: "
                f"{list(split_mapping.keys())}"
            )

    if gwss not in train_mapping:
        raise ValueError(
            f"Could not find the GWSS class '{gwss}'.\n"
            f"Available classes: {list(train_mapping.keys())}\n"
            "Update GWSS_CLASS_NAME to match your folder name."
        )

    loaders = {
        split_name: DataLoader(
            dataset,
            batch_size=batch,
            shuffle=(split_name == "train"),
            num_workers=workers,
        )
        for split_name, dataset in image_datasets.items()
    }

    print("\nClasses and labels:")
    for class_name, class_index in train_mapping.items():
        print(f"  {class_name}: {class_index}")

    print("\nImages per split:")
    for split_name, dataset in image_datasets.items():
        print(f"  {split_name}: {len(dataset)}")

    return loaders, image_datasets["train"].classes


# ============================================================
# CREATE THE MODEL
# ============================================================

def create_model(num_classes, device):
    """
    Load an ImageNet-pretrained EfficientNet-B0 and replace its
    final layer with one output for each insect class.
    """

    weights = EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)

    # The last layer originally predicts ImageNet classes.
    # Replace it with a layer that predicts our insect classes.
    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(input_features, num_classes)

    return model.to(device)



def run_epoch(model, loader, criterion, device, optimizer=None):
    """
    Run one epoch.

    If an optimizer is provided, train the model.
    Otherwise, evaluate without changing the weights.
    """

    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_correct = 0
    total_images = 0

    with torch.set_grad_enabled(is_training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_training:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            predictions = outputs.argmax(dim=1)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (predictions == labels).sum().item()
            total_images += batch_size

    average_loss = total_loss / total_images
    accuracy = total_correct / total_images

    return average_loss, accuracy


def train_model(model, loaders, device, classes):
    criterion = nn.CrossEntropyLoss()

    # This fine-tunes all EfficientNet layers.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    best_val_loss = float("inf")
    best_weights = None
    best_epoch = None

    for epoch in range(epochs):
        train_loss, train_accuracy = run_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )

        val_loss, val_accuracy = run_epoch(
            model=model,
            loader=loaders["validation"],
            criterion=criterion,
            device=device,
        )

        print(
            f"Epoch {epoch + 1}/{NUM_EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train accuracy: {train_accuracy:.4f} | "
            f"Validation loss: {val_loss:.4f} | "
            f"Validation accuracy: {val_accuracy:.4f}"
        )

        # Choose the checkpoint using validation data, not test data.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)

    model_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": best_weights,
            "classes": classes,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
        },
        model_path,
    )

    print(f"\nBest model: epoch {best_epoch}")
    print(f"Saved model to: {model_path.resolve()}")

    return model



def evaluate_model(model, loader, classes, device, split_name):
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.numpy())
            all_predictions.extend(predictions.cpu().numpy())

    class_indices = list(range(len(classes)))

    print(f"\n{'=' * 60}")
    print(f"{split_name.upper()} RESULTS")
    print(f"{'=' * 60}")

    print(f"\nAccuracy: {accuracy_score(all_labels, all_predictions):.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=class_indices,
            target_names=classes,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print("Rows = actual class; columns = predicted class")
    print(f"Class order: {classes}")
    print(
        confusion_matrix(
            all_labels,
            all_predictions,
            labels=class_indices,
        )
    )

    print(
        f"\nFind '{gwss}' in the classification report "
        "to see its precision, recall, and F1 score."
    )



def main():
    set_seed(random_seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    loaders, classes = create_data_loaders()

    model = create_model(
        num_classes=len(classes),
        device=device,
    )

    model = train_model(
        model=model,
        loaders=loaders,
        device=device,
        classes=classes,
    )

    # Use validation results while developing the experiment.
    evaluate_model(
        model=model,
        loader=loaders["validation"],
        classes=classes,
        device=device,
        split_name="validation",
    )

    # Evaluate on the test set once your experiment choices are fixed.
    # Uncomment this block when you are ready for the final evaluation.
    #
    # evaluate_model(
    #     model=model,
    #     loader=loaders["test"],
    #     classes=classes,
    #     device=device,
    #     split_name="test",
    # )


if __name__ == "__main__":
    main()