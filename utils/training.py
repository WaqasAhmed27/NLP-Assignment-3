from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset


class DictTensorDataset(Dataset):
    def __init__(self, tensors: Dict[str, torch.Tensor]):
        self.tensors = tensors
        self.length = next(iter(tensors.values())).size(0)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return {name: tensor[index] for name, tensor in self.tensors.items()}


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {name: tensor.to(device) for name, tensor in batch.items()}


def build_loader(tensors: Dict[str, torch.Tensor], batch_size: int, shuffle: bool = False) -> DataLoader:
    dataset = DictTensorDataset(tensors)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def compute_encoder_loss(outputs: dict, batch: Dict[str, torch.Tensor], category_weight: float = 0.8, detail_weight: float = 0.5) -> torch.Tensor:
    sentiment_weight = torch.tensor([1.0, 2.5, 1.0], device=outputs["sentiment_logits"].device)
    sentiment_loss = torch.nn.functional.cross_entropy(outputs["sentiment_logits"], batch["sentiment"], weight=sentiment_weight)
    category_loss = torch.nn.functional.cross_entropy(outputs["category_logits"], batch["category"])
    detail_loss = torch.nn.functional.cross_entropy(outputs["detail_logits"], batch["detail"])
    return sentiment_loss + category_weight * category_loss + detail_weight * detail_loss

@torch.no_grad()
def evaluate_encoder(model, loader: DataLoader, device: torch.device) -> Tuple[dict, pd.DataFrame]:
    model.eval()
    losses: List[float] = []
    sentiment_true, sentiment_pred = [], []
    category_true, category_pred = [], []
    detail_true, detail_pred = [], []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch["input_ids"], batch["attention_mask"])
        loss = compute_encoder_loss(outputs, batch)
        losses.append(float(loss.item()))
        sentiment_true.extend(batch["sentiment"].cpu().tolist())
        sentiment_pred.extend(outputs["sentiment_logits"].argmax(dim=-1).cpu().tolist())
        category_true.extend(batch["category"].cpu().tolist())
        category_pred.extend(outputs["category_logits"].argmax(dim=-1).cpu().tolist())
        detail_true.extend(batch["detail"].cpu().tolist())
        detail_pred.extend(outputs["detail_logits"].argmax(dim=-1).cpu().tolist())

    metrics = {
        "loss": float(np.mean(losses)),
        "sentiment_accuracy": accuracy_score(sentiment_true, sentiment_pred),
        "sentiment_macro_f1": f1_score(sentiment_true, sentiment_pred, average="macro"),
        "category_accuracy": accuracy_score(category_true, category_pred),
        "category_macro_f1": f1_score(category_true, category_pred, average="macro"),
        "detail_accuracy": accuracy_score(detail_true, detail_pred),
        "detail_macro_f1": f1_score(detail_true, detail_pred, average="macro"),
        "sentiment_report": classification_report(sentiment_true, sentiment_pred, output_dict=True, zero_division=0),
        "category_report": classification_report(category_true, category_pred, output_dict=True, zero_division=0),
        "detail_report": classification_report(detail_true, detail_pred, output_dict=True, zero_division=0),
    }
    predictions = pd.DataFrame(
        {
            "sentiment_true": sentiment_true,
            "sentiment_pred": sentiment_pred,
            "category_true": category_true,
            "category_pred": category_pred,
            "detail_true": detail_true,
            "detail_pred": detail_pred,
        }
    )
    return metrics, predictions


def train_encoder(model, train_loader: DataLoader, valid_loader: DataLoader, optimizer, device: torch.device, epochs: int) -> dict:
    history = {"train_loss": [], "valid_loss": [], "valid_sentiment_f1": [], "valid_category_f1": [], "valid_detail_f1": []}
    best_state = None
    best_score = -1.0

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=3e-4,
        steps_per_epoch=len(train_loader),
        epochs=epochs,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses: List[float] = []
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad()
            outputs = model(batch["input_ids"], batch["attention_mask"])
            loss = compute_encoder_loss(outputs, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(float(loss.item()))

        valid_metrics, _ = evaluate_encoder(model, valid_loader, device)
        history["train_loss"].append(float(np.mean(epoch_losses)))
        history["valid_loss"].append(valid_metrics["loss"])
        history["valid_sentiment_f1"].append(valid_metrics["sentiment_macro_f1"])
        history["valid_category_f1"].append(valid_metrics["category_macro_f1"])
        history["valid_detail_f1"].append(valid_metrics["detail_macro_f1"])

        score = valid_metrics["sentiment_macro_f1"] + valid_metrics["category_macro_f1"] + 0.5 * valid_metrics["detail_macro_f1"]
        if score > best_score:
            best_score = score
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

        print(f"Epoch {epoch}/{epochs} | train_loss={np.mean(epoch_losses):.4f} | val_loss={valid_metrics['loss']:.4f} | sent_f1={valid_metrics['sentiment_macro_f1']:.4f} | cat_f1={valid_metrics['category_macro_f1']:.4f} | detail_f1={valid_metrics['detail_macro_f1']:.4f} | score={score:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return history

@torch.no_grad()
def extract_embeddings(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    chunks: List[np.ndarray] = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch["input_ids"], batch["attention_mask"])
        chunks.append(outputs["pooled_embedding"].cpu().numpy())
    return np.vstack(chunks)


def cosine_topk(query_embeddings: np.ndarray, key_embeddings: np.ndarray, k: int, exclude_self: bool = False, min_similarity: float = 0.75) -> Tuple[np.ndarray, np.ndarray]:
    query_norm = query_embeddings / np.linalg.norm(query_embeddings, axis=1, keepdims=True).clip(min=1e-8)
    key_norm = key_embeddings / np.linalg.norm(key_embeddings, axis=1, keepdims=True).clip(min=1e-8)
    sims = query_norm @ key_norm.T
    if exclude_self and query_embeddings.shape[0] == key_embeddings.shape[0]:
        np.fill_diagonal(sims, -1.0)
    indices = np.argsort(-sims, axis=1)[:, :k]
    scores = np.take_along_axis(sims, indices, axis=1)
    # mask out low quality retrievals
    indices[scores < min_similarity] = -1
    scores[scores < min_similarity] = 0.0
    return indices, scores


@torch.no_grad()
def evaluate_decoder(model, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    losses = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch["input_ids"], batch["attention_mask"], labels=batch["labels"])
        loss = outputs["loss"]
        loss = loss.mean()   # ← same fix as training
        losses.append(float(loss.item()))
    mean_loss = float(np.mean(losses))
    return {"loss": mean_loss, "perplexity": float(np.exp(min(mean_loss, 20.0)))}

def train_decoder(model, train_loader: DataLoader, valid_loader: DataLoader, optimizer, device: torch.device, epochs: int) -> dict:
    history = {"train_loss": [], "valid_loss": [], "valid_perplexity": []}
    best_state = None
    best_valid = float("inf")

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=3e-4,
        steps_per_epoch=len(train_loader),
        epochs=epochs,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad()
            outputs = model(batch["input_ids"], batch["attention_mask"], labels=batch["labels"])

            loss = outputs["loss"]
            loss = loss.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(float(loss.item()))

        valid_metrics = evaluate_decoder(model, valid_loader, device)
        history["train_loss"].append(float(np.mean(epoch_losses)))
        history["valid_loss"].append(valid_metrics["loss"])
        history["valid_perplexity"].append(valid_metrics["perplexity"])
        if valid_metrics["loss"] < best_valid:
            best_valid = valid_metrics["loss"]
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

        print(f"Epoch {epoch}/{epochs} | train_loss={np.mean(epoch_losses):.4f} | val_loss={valid_metrics['loss']:.4f} | perplexity={valid_metrics['perplexity']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return history

def save_history_plot(history: dict, title: str, output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    for name, values in history.items():
        plt.plot(values, marker="o", label=name)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_confusion_matrix(cm: np.ndarray, labels: List[str], title: str, output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(title)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_text(path: str, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
