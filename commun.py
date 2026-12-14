"""Fonctions partagées par les parties C à F."""
import copy
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from torch import nn

FOLDER = Path(__file__).parent
SEEDS = [42, 43, 44]
data = np.load(FOLDER / "bank_prepared.npz")


def tensor(name):
    return torch.tensor(data[name], dtype=torch.float32)


X_train, X_val, X_test = tensor("X_train"), tensor("X_val"), tensor("X_test")
y_train, y_val, y_test = tensor("y_train"), tensor("y_val"), tensor("y_test")
loss_fn = nn.BCEWithLogitsLoss()

# Configuration de référence : on ne change qu'un paramètre à la fois
BASE = dict(hidden=(32,), activation=nn.ELU, lr=0.001, batch=64, epochs=50,
            optimizer="Adam", init="Défaut PyTorch", dropout=0.0, l1=0.0,
            l2=0.0, patience=None, n_train=None)


def build(n_inputs, hidden, activation, init, dropout):
    layers, size = [], n_inputs
    for n in hidden:
        layers += [nn.Linear(size, n), activation()]
        if dropout:
            layers.append(nn.Dropout(dropout))
        size = n
    model = nn.Sequential(*layers, nn.Linear(size, 1))

    methods = {"Aléatoire N(0,1)": nn.init.normal_,
               "Xavier": nn.init.xavier_uniform_,
               "He": lambda w: nn.init.kaiming_uniform_(w, nonlinearity="relu"),
               "Zéros": nn.init.zeros_}
    if init in methods:
        for layer in model:
            if isinstance(layer, nn.Linear):
                methods[init](layer.weight)
                nn.init.zeros_(layer.bias)
    return model


def train(seed=42, X=None, X_validation=None, **changes):
    """Entraîne un modèle. Renvoie (modèle, courbes, durée)."""
    cfg = {**BASE, **changes}
    X = X_train if X is None else X
    X_validation = X_val if X_validation is None else X_validation
    y = y_train
    if cfg["n_train"]:  # sous-échantillon, pour provoquer l'overfitting
        keep = torch.randperm(
            len(X), generator=torch.Generator().manual_seed(0))[:cfg["n_train"]]
        X, y = X[keep], y[keep]

    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)  # ordre des batchs
    model = build(X.shape[1], cfg["hidden"], cfg["activation"],
                  cfg["init"], cfg["dropout"])
    optimizers = {"Adam": torch.optim.Adam, "SGD": torch.optim.SGD,
                  "RMSprop": torch.optim.RMSprop}
    optimizer = optimizers[cfg["optimizer"]](
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["l2"])

    history = {"train": [], "val": []}
    best_loss, best_state, waited = float("inf"), None, 0
    start = time.perf_counter()
    for _ in range(cfg["epochs"]):
        model.train()
        for batch in torch.randperm(len(X), generator=order).split(cfg["batch"]):
            optimizer.zero_grad()
            loss = loss_fn(model(X[batch]).squeeze(1), y[batch])
            if cfg["l1"]:
                loss = loss + cfg["l1"] * sum(
                    p.abs().sum() for n, p in model.named_parameters()
                    if "weight" in n)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            history["train"].append(loss_fn(model(X).squeeze(1), y).item())
            history["val"].append(
                loss_fn(model(X_validation).squeeze(1), y_val).item())

        if cfg["patience"]:  # Early Stopping
            if history["val"][-1] < best_loss:
                best_loss, waited = history["val"][-1], 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                waited += 1
                if waited >= cfg["patience"]:
                    break
    if best_state:
        model.load_state_dict(best_state)
    return model, history, time.perf_counter() - start


def probabilities(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(X).squeeze(1)).numpy()


def best_threshold(model, X_validation=None):
    """Seuil qui maximise le F1 sur la validation."""
    p = probabilities(model, X_val if X_validation is None else X_validation)
    return max(np.arange(0.05, 0.96, 0.01),
               key=lambda t: f1_score(y_val.numpy(), p >= t, zero_division=0))


def nb_parameters(model):
    return sum(p.numel() for p in model.parameters())


@lru_cache(maxsize=None)  # évite de réentraîner la référence plusieurs fois
def run(seed, changes):
    model, history, duration = train(seed, **dict(changes))
    y_true = y_test.numpy()
    p_test = probabilities(model, X_test)
    y_pred = p_test >= best_threshold(model)
    with torch.no_grad():
        loss_val = loss_fn(model(X_val).squeeze(1), y_val).item()
        loss_test = loss_fn(model(X_test).squeeze(1), y_test).item()
    val = history["val"]
    # 1re epoch à moins de 1 % de la meilleure loss de validation
    converged = next((i + 1 for i, v in enumerate(val)
                      if v <= 1.01 * np.nanmin(val)), len(val))
    metrics = {
        "Paramètres": nb_parameters(model),
        "Loss train": history["train"][int(np.nanargmin(val))]
        if dict(changes).get("patience") else history["train"][-1],
        "Loss val": loss_val,
        "Loss test": loss_test,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, p_test),
        "Epoch conv.": converged,
        "Epochs faites": len(val),
        "Durée (s)": duration}
    return history, metrics


def compare(configs, name):
    """Compare des configurations sur 3 seeds et sauvegarde les tableaux."""
    rows, details, curves = [], [], {}
    for label, changes in configs.items():
        print(f"[{name}] {label}...")
        results = [run(seed, tuple(changes.items())) for seed in SEEDS]
        metrics = pd.DataFrame([m for _, m in results])
        details.append(metrics.assign(Configuration=label, Seed=SEEDS))
        rows.append({"Configuration": label, **metrics.mean().to_dict(),
                     "AUC écart-type": metrics["AUC"].std()})
        shortest = min(len(h["val"]) for h, _ in results)
        curves[label] = {k: np.mean([h[k][:shortest] for h, _ in results], axis=0)
                         for k in ("train", "val")}
    table = pd.DataFrame(rows).round(4)
    table.to_csv(FOLDER / f"tableau_{name}.csv", index=False)
    pd.concat(details).to_csv(FOLDER / f"details_{name}.csv", index=False)
    print(table.to_string(index=False), "\n")
    return curves


def plot_curves(curves, title, filename):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, key, part in zip(axes, ["train", "val"],
                             ["entraînement", "validation"]):
        for label, c in curves.items():
            ax.plot(range(1, len(c[key]) + 1), c[key], label=label)
        ax.set_title(f"{title} : {part}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Binary Cross-Entropy")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FOLDER / filename, dpi=150)
    plt.close()