"""Partie D : architectures, non-linéarité et frontières de décision."""
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import nn

from commun import (FOLDER, X_test, X_train, compare, plot_curves,
                    probabilities, train, y_test)

# 1. Architectures (Tableau C) et activation linéaire contre non linéaire
architectures = {
    "Sans couche cachée": {"hidden": ()},
    "1 couche (8)": {"hidden": (8,)},
    "1 couche (32)": {"hidden": (32,)},
    "1 couche (128)": {"hidden": (128,)},
    "2 couches (64, 32)": {"hidden": (64, 32)},
    "3 couches (64, 32, 16)": {"hidden": (64, 32, 16)},
    "2 couches LINÉAIRES (64, 32)": {"hidden": (64, 32),
                                     "activation": nn.Identity},
}
plot_curves(compare(architectures, "architectures"), "Architectures",
            "partie_d_loss.png")

# 2. Représentation 2D (PCA) : probabilités d'un modèle linéaire et d'un MLP
pca = PCA(n_components=2).fit(X_train.numpy())
points = pca.transform(X_test.numpy())
linear, _, _ = train(hidden=())
mlp, _, _ = train()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
axes[0].scatter(*points.T, c=y_test.numpy(), s=4, cmap="coolwarm")
axes[0].set_title("Classes réelles (bleu : non, rouge : oui)")
for ax, model, title in [(axes[1], linear, "Sans couche cachée"),
                         (axes[2], mlp, "MLP (32)")]:
    s = ax.scatter(*points.T, c=probabilities(model, X_test), s=4,
                   cmap="viridis", vmin=0, vmax=0.8)
    ax.set_title(f"Probabilité prédite : {title}")
for ax in axes:
    ax.set_xlabel("Composante principale 1")
    ax.set_ylabel("Composante principale 2")
fig.colorbar(s, ax=axes[2])
plt.tight_layout()
plt.savefig(FOLDER / "partie_d_pca.png", dpi=150)
plt.close()

# 3. XOR : vraies frontières de décision à deux variables
X_xor = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y_xor = torch.tensor([0., 1., 1., 0.])
grid = np.linspace(-0.5, 1.5, 200)
xx, yy = np.meshgrid(grid, grid)
cells = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, title, layers in [
        (axes[0], "Sans couche cachée", [nn.Linear(2, 1)]),
        (axes[1], "MLP (8 neurones, Tanh)",
         [nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)])]:
    torch.manual_seed(42)
    model = nn.Sequential(*layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(1000):
        optimizer.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(
            model(X_xor).squeeze(1), y_xor).backward()
        optimizer.step()
    ax.contourf(xx, yy, probabilities(model, cells).reshape(xx.shape),
                levels=np.linspace(0, 1, 11), cmap="coolwarm", alpha=0.7)
    ax.scatter(*X_xor.T, c=y_xor, cmap="coolwarm", edgecolors="black", s=120)
    correct = int(((probabilities(model, X_xor) > 0.5) == y_xor.numpy()).sum())
    ax.set_title(f"XOR, {title} : {correct}/4 corrects")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
plt.tight_layout()
plt.savefig(FOLDER / "partie_d_xor.png", dpi=150)
plt.close()