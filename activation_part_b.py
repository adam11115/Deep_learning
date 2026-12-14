"""Partie B : comparaison de 5 fonctions d'activation (MLP à 1 couche cachée)."""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from torch import nn

SEEDS = [42, 43, 44]   #3 random starting points for the weights initialization
HIDDEN = 32            #32 neurons in the hidden layer
LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 50

ACTIVATIONS = {"Sigmoid": nn.Sigmoid, "Tanh": nn.Tanh, "ReLU": nn.ReLU,
               "Leaky ReLU": nn.LeakyReLU, "ELU": nn.ELU}                     #the different activation functions used to be compared  

FOLDER = Path(__file__).parent
data = np.load(FOLDER / "bank_prepared.npz")


def tensor(name):
    return torch.tensor(data[name], dtype=torch.float32)


X_train, X_val, X_test = tensor("X_train"), tensor("X_val"), tensor("X_test")
y_train, y_val, y_test = tensor("y_train"), tensor("y_val"), tensor("y_test")
loss_fn = nn.BCEWithLogitsLoss()


def run(activation, seed):
    """Entraîne un modèle et renvoie ses courbes et ses métriques."""
    torch.manual_seed(seed)  # mêmes poids initiaux et mêmes batchs
    model = nn.Sequential(nn.Linear(X_train.shape[1], HIDDEN),                           # 48 inputs → 32 neurons
                          activation(),                                                  # the only thing that changes
                          nn.Linear(HIDDEN, 1))                                          # 32 → 1 output
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_losses, val_losses = [], []
    start = time.perf_counter()
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(X_train)).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss = loss_fn(model(X_train[batch]).squeeze(1), y_train[batch])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            train_losses.append(
                loss_fn(model(X_train).squeeze(1), y_train).item())
            val_losses.append(loss_fn(model(X_val).squeeze(1), y_val).item())
    duration = time.perf_counter() - start

    with torch.no_grad():
        p_val = torch.sigmoid(model(X_val).squeeze(1)).numpy()
        z_test = model(X_test).squeeze(1)
        test_loss = loss_fn(z_test, y_test).item()
        p_test = torch.sigmoid(z_test).numpy()

    # Seuil choisi sur la validation, puis appliqué au test
    thresholds = np.arange(0.05, 0.96, 0.01)
    threshold = max(thresholds,
                    key=lambda t: f1_score(y_val.numpy(), p_val >= t))
    y_true, y_pred = y_test.numpy(), p_test >= threshold

    metrics = {"Loss val": val_losses[-1],
               "Loss test": test_loss,
               "Accuracy": accuracy_score(y_true, y_pred),
               "Precision": precision_score(y_true, y_pred),
               "Recall": recall_score(y_true, y_pred),
               "F1": f1_score(y_true, y_pred),
               "AUC": roc_auc_score(y_true, p_test),
               "Durée (s)": duration}
    return train_losses, val_losses, metrics


rows = []
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

for name, activation in ACTIVATIONS.items():                                    #tries the different activation functions and stores the results for each of them
    results = []
    for seed in SEEDS:
        print(f"{name}, seed {seed}...")
        results.append(run(activation, seed))

    # Moyennes sur les seeds
    axes[0].plot(np.mean([r[0] for r in results], axis=0), label=name)
    axes[1].plot(np.mean([r[1] for r in results], axis=0), label=name)
    metrics = pd.DataFrame([r[2] for r in results])
    row = {"Activation": name, **metrics.mean().to_dict()}
    row["AUC écart-type"] = metrics["AUC"].std()
    rows.append(row)

for ax, title in zip(axes, ["Loss d'entraînement", "Loss de validation"]):
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary Cross-Entropy")
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FOLDER / "partie_b_loss.png", dpi=150)
plt.close()

table = pd.DataFrame(rows).round(4)
table.to_csv(FOLDER / "tableau_a_activations.csv", index=False)
print("\n" + table.to_string(index=False))