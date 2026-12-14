"""Partie A : ANN à une seule couche entraînable (aucune couche cachée)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from torch import nn

# Hyperparamètres (à reporter dans le rapport)
SEED = 42
LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 50

FOLDER = Path(__file__).parent
torch.manual_seed(SEED)

# 1. Données préparées par prepare_data.py
data = np.load(FOLDER / "bank_prepared.npz")


def tensor(name):
    return torch.tensor(data[name], dtype=torch.float32)


X_train, X_val, X_test = tensor("X_train"), tensor("X_val"), tensor("X_test")
y_train, y_val, y_test = tensor("y_train"), tensor("y_val"), tensor("y_test")

# 2. Modèle : z = Wx + b (la sigmoid est incluse dans la loss)
model = nn.Linear(X_train.shape[1], 1)
loss_fn = nn.BCEWithLogitsLoss()  # sigmoid + Binary Cross-Entropy
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

print(model)
print("Nombre de paramètres :", sum(p.numel() for p in model.parameters()))

# 3. Entraînement par mini-batchs
train_losses, val_losses = [], []
print("Pre training weights:", model.weight.data)
print("Pre training bias:", model.bias.data)
for epoch in range(1, EPOCHS + 1):
    for batch in torch.randperm(len(X_train)).split(BATCH_SIZE):
        optimizer.zero_grad()
        loss = loss_fn(model(X_train[batch]).squeeze(1), y_train[batch])
        loss.backward()   # calcul des gradients
        optimizer.step()  # mise à jour de W et b

    with torch.no_grad():
        train_losses.append(loss_fn(model(X_train).squeeze(1), y_train).item())
        val_losses.append(loss_fn(model(X_val).squeeze(1), y_val).item())
    if epoch % 5 == 0:
        print(f"Epoch {epoch:3d} | train {train_losses[-1]:.4f} "
              f"| val {val_losses[-1]:.4f}")

print("post training weights:", model.weight.data)
print("post training bias:", model.bias.data)
# 4. Courbes de loss
plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), train_losses, label="Train")
plt.plot(range(1, EPOCHS + 1), val_losses, label="Validation")
plt.title("ANN à une seule couche : évolution de la loss")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(FOLDER / "partie_a_loss.png", dpi=150, bbox_inches="tight")
plt.close()

# 5. Seuil de décision choisi sur la VALIDATION (classes déséquilibrées)
with torch.no_grad():
    p_val = torch.sigmoid(model(X_val).squeeze(1)).numpy()
    p_test = torch.sigmoid(model(X_test).squeeze(1)).numpy()

thresholds = np.arange(0.05, 0.96, 0.01)
scores = [f1_score(y_val.numpy(), p_val >= t) for t in thresholds]
threshold = thresholds[int(np.argmax(scores))]

# 6. Évaluation sur le test
y_true = y_test.numpy().astype(int)
y_pred = (p_test >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

print(f"\nSeuil choisi    : {threshold:.2f}")
print(f"Loss test       : "
      f"{loss_fn(model(X_test).squeeze(1), y_test).item():.4f}")
print(f"Accuracy        : {accuracy_score(y_true, y_pred):.4f}")
print(f"Precision       : {precision_score(y_true, y_pred):.4f}")
print(f"Recall          : {recall_score(y_true, y_pred):.4f}")
print(f"Specificity     : {tn / (tn + fp):.4f}")
print(f"F1-score        : {f1_score(y_true, y_pred):.4f}")
print(f"ROC AUC         : {roc_auc_score(y_true, p_test):.4f}")
print(f"Average Precision : {average_precision_score(y_true, p_test):.4f}")
print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")

# 7. Exemples de prédictions (tirés au hasard dans le test)
print("\nRéel | Probabilité | Prédit | Erreur |y - p|")
for i in np.random.default_rng(SEED).choice(len(y_true), 10, replace=False):
    print(f"{y_true[i]:4d} | {p_test[i]:11.3f} | {y_pred[i]:6d} "
          f"| {abs(y_true[i] - p_test[i]):.3f}")

# 8. Interprétation : les poids les plus forts et le biais
names = data["feature_names"]
weights = model.weight.detach().numpy()[0]
print(f"\nBiais : {model.bias.item():.3f}")
print("10 poids les plus forts en valeur absolue :")
for i in np.argsort(np.abs(weights))[::-1][:10]:
    print(f"  {names[i]:<28} {weights[i]:+.3f}")