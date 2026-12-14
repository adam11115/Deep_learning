"""Partie E : underfitting, bon ajustement et overfitting."""
import matplotlib.pyplot as plt
import numpy as np

from commun import FOLDER, train

cases = {
    "Underfitting\n(sans couche cachée, SGD lr=0.0001)":
        {"hidden": (), "optimizer": "SGD", "lr": 0.0001},
    "Bon ajustement\n(32 neurones, Early Stopping)":
        {"patience": 5},
    "Overfitting\n(256-256, 500 exemples, 200 epochs)":
        {"hidden": (256, 256), "n_train": 500, "epochs": 200},
}

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (title, changes) in zip(axes, cases.items()):
    _, h, _ = train(**changes)
    best = int(np.argmin(h["val"]))
    ax.plot(range(1, len(h["train"]) + 1), h["train"], label="Train")
    ax.plot(range(1, len(h["val"]) + 1), h["val"], label="Validation")
    ax.axvline(best + 1, color="gray", linestyle="--",
               label="Meilleure validation")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary Cross-Entropy")
    ax.legend()
    ax.grid(alpha=0.3)
    name = title.split("\n")[0]
    print(f"{name:<15} | train final {h['train'][-1]:.4f} | val finale "
          f"{h['val'][-1]:.4f} | meilleure val {h['val'][best]:.4f} "
          f"(epoch {best + 1})")
plt.tight_layout()
plt.savefig(FOLDER / "partie_e_ajustement.png", dpi=150)
plt.close()