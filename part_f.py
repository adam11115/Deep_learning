"""Partie F : évaluation finale sur le jeu de test (classe positive : oui)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay, average_precision_score,
                             confusion_matrix, roc_auc_score)

from commun import (FOLDER, X_test, best_threshold, probabilities, train,
                    y_test)

# Modèle final : à choisir avec la loss de VALIDATION (tableaux C et D)
FINAL = {"hidden": (32,), "patience": 5}

model, _, _ = train(seed=42, **FINAL)
threshold = best_threshold(model)
p = probabilities(model, X_test)
y = y_test.numpy().astype(int)
pred = (p >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()

precision, recall = tp / (tp + fp), tp / (tp + fn)
results = {
    "Seuil": threshold,
    "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    "Accuracy": (tp + tn) / len(y),
    "Error Rate": (fp + fn) / len(y),
    "Precision": precision,
    "Recall (TPR)": recall,
    "Specificity": tn / (tn + fp),
    "FPR": fp / (fp + tn),
    "F1": 2 * precision * recall / (precision + recall),
    "ROC AUC": roc_auc_score(y, p),
    "Average Precision": average_precision_score(y, p),
    "Prévalence": y.mean(),
}
for name, value in results.items():
    print(f"{name:<18}: {value:.4f}" if isinstance(value, float)
          else f"{name:<18}: {value}")
pd.DataFrame([results]).round(4).to_csv(
    FOLDER / "tableau_final.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
ConfusionMatrixDisplay.from_predictions(
    y, pred, display_labels=["non", "oui"], ax=axes[0], colorbar=False)
axes[0].set_title(f"Matrice de confusion (seuil {threshold:.2f})")
axes[0].set_xlabel("Classe prédite")
axes[0].set_ylabel("Classe réelle")
RocCurveDisplay.from_predictions(y, p, ax=axes[1], name="MLP")
axes[1].plot([0, 1], [0, 1], "--", color="gray", label="Hasard")
axes[1].set_title("Courbe ROC")
axes[1].legend()
PrecisionRecallDisplay.from_predictions(y, p, ax=axes[2], name="MLP")
axes[2].axhline(y.mean(), linestyle="--", color="gray", label="Hasard")
axes[2].set_title("Courbe Precision-Recall")
axes[2].legend()
plt.tight_layout()
plt.savefig(FOLDER / "partie_f_evaluation.png", dpi=150)
plt.close()

# Les erreurs les plus marquantes
order = np.argsort(p)
false_pos = [i for i in order[::-1] if y[i] == 0][:3]
false_neg = [i for i in order if y[i] == 1][:3]
print("\nFaux positifs les plus sûrs (probabilités) :", p[false_pos].round(3))
print("Faux négatifs les plus sûrs (probabilités) :", p[false_neg].round(3))