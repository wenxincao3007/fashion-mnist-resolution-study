import argparse
import hashlib
import logging
import os
from copy import deepcopy
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
LOGGER = logging.getLogger(__name__)
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import FashionMNIST


class OfficialFashionMNIST(FashionMNIST):
    mirrors = [
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
    ]
    # Digests of the publisher's original, decompressed IDX files.
    raw_sha256 = {
        "train-images-idx3-ubyte": "c59f468a2f672dc815687fe0f83887768d799fd8a3f3276145d20f83aa44d888",
        "train-labels-idx1-ubyte": "bad3541b69d912435c50bb6ba87bec294ff4f6a2e1246121d8633921760443d9",
        "t10k-images-idx3-ubyte": "5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b",
        "t10k-labels-idx1-ubyte": "0402a96d92fd2663957122ceb108a494c5af83dab82d92729df917d7dec38c34",
    }

    def _check_legacy_exist(self):
        # Always use the verified IDX files instead of legacy tensor caches.
        return False

    def _check_exists(self):
        for name, expected in self.raw_sha256.items():
            if self.train != name.startswith("train"):
                continue
            path = Path(self.raw_folder) / name
            if not path.is_file():
                return False
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    return False
        return True


def make_models():
    mlp = nn.Sequential(
        nn.Flatten(), nn.Linear(784, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10),
    )
    cnn = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 10),
    )
    return {"MLP": mlp, "CNN": cnn}


def train_epoch(model, batches, loss_fn, optimizer, augment=None):
    model.train()
    loss_total = 0.0
    correct = 0
    for images, labels in batches:
        if augment is not None:
            images = augment(images)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        loss_total += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
    return loss_total / len(batches.dataset), correct / len(batches.dataset)


@torch.inference_mode()
def evaluate(model, batches, loss_fn):
    model.eval()
    loss_total = 0.0
    predictions = []
    targets = []
    for images, labels in batches:
        logits = model(images)
        loss_total += loss_fn(logits, labels).item() * labels.size(0)
        predictions.append(logits.argmax(dim=1))
        targets.append(labels)
    predicted = torch.cat(predictions)
    actual = torch.cat(targets)
    accuracy = (predicted == actual).sum().item() / actual.numel()
    return loss_total / actual.numel(), accuracy, predicted, actual


def train_to_best(name, model, training, validation, options, augment=None):
    batches = DataLoader(
        training, batch_size=options.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(options.seed),
    )
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=options.learning_rate)
    history = []
    best_score = (-1.0, float("-inf"))
    start = perf_counter()
    for epoch in range(1, options.epochs + 1):
        epoch_start = perf_counter()
        train_loss, train_accuracy = train_epoch(model, batches, loss_fn, optimizer, augment)
        val_loss, val_accuracy, _, _ = evaluate(model, validation, loss_fn)
        elapsed = perf_counter() - epoch_start
        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
            "val_loss": val_loss, "val_accuracy": val_accuracy, "seconds": elapsed,
        })
        score = (val_accuracy, -val_loss)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        LOGGER.info(
            "%s %02d/%02d  train=%.2f%%  val=%.2f%%  %.1fs",
            name, epoch, options.epochs, train_accuracy * 100, val_accuracy * 100, elapsed,
        )

    training_seconds = perf_counter() - start
    model.load_state_dict(best_state)
    return {
        "best_epoch": best_epoch, "best_val_accuracy": best_score[0],
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_seconds": training_seconds, "history": history,
    }, best_state


def test_model(model, test, classes):
    test_loss, accuracy, predicted, actual = evaluate(model, test, nn.CrossEntropyLoss())
    labels = list(range(len(classes)))
    per_class = classification_report(
        actual.numpy(), predicted.numpy(), labels=labels, target_names=classes,
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(actual.numpy(), predicted.numpy(), labels=labels)
    summary = {
        "test_accuracy": accuracy, "test_macro_f1": per_class["macro avg"]["f1-score"],
        "test_loss": test_loss, "per_class": per_class, "confusion_matrix": matrix.tolist(),
    }
    return summary, predicted


def split_development(development, split_seed):
    training_indices, validation_indices = train_test_split(
        torch.arange(len(development)).numpy(), test_size=6000, random_state=split_seed,
        stratify=development.targets.numpy(),
    )
    data = development.data.unsqueeze(1).float().div_(255)
    training = TensorDataset(data[training_indices], development.targets[training_indices])
    validation = TensorDataset(data[validation_indices], development.targets[validation_indices])
    return training, validation



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-data", required=True, action="store_true")
    parser.parse_args()
    for training in [True, False]:
        data = OfficialFashionMNIST(ROOT / "data", train=training, download=True)
        if not data._check_exists():
            raise RuntimeError("IDX hash mismatch")
        print(len(data), "verified")
