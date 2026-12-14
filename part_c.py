"""Partie C : initialisation, hyperparamètres et régularisation."""
from commun import compare, plot_curves

studies = {
    "init": ("Initialisation", {
        name: {"init": name} for name in
        ["Défaut PyTorch", "Aléatoire N(0,1)", "Xavier", "He", "Zéros"]}),
    "learning_rate": ("Learning rate", {
        f"lr={v}": {"lr": v} for v in [0.001, 0.01, 0.1, 0.5]}),
    "batch": ("Batch size", {
        f"batch={v}": {"batch": v} for v in [32, 64, 256]}),
    "epochs": ("Epochs", {
        f"epochs={v}": {"epochs": v} for v in [5, 20, 50, 100]}),
    "optimizer": ("Optimizer", {
        v: {"optimizer": v} for v in ["SGD", "Adam", "RMSprop"]}),
    "regularisation": ("Régularisation", {
        "Aucune": {},
        "L1 (1e-4)": {"l1": 1e-4},
        "L2 (1e-4)": {"l2": 1e-4},
        "Dropout 0.3": {"dropout": 0.3},
        "Early Stopping": {"patience": 5}}),
}

for name, (title, configs) in studies.items():
    plot_curves(compare(configs, name), title, f"partie_c_{name}.png")