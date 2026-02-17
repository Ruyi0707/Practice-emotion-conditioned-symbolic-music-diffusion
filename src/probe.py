import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def load_X(name, t):
    return np.load(f"outputs/repr/X_{name}_t{t}.npy")

def main():
    os.makedirs("outputs/figures", exist_ok=True)

    Y = np.load("outputs/repr/labels.npy")
    layers = ["down1", "down2", "mid"]
    t_list = [10, 50, 90]

    heat = np.zeros((len(layers), len(t_list)), dtype=float)

    for i, layer in enumerate(layers):
        for j, t in enumerate(t_list):
            X = load_X(layer, t)

            Xtr, Xte, ytr, yte = train_test_split(
                X, Y, test_size=0.2, random_state=42, stratify=Y
            )

            clf = LogisticRegression(max_iter=2000, n_jobs=1)
            clf.fit(Xtr, ytr)
            pred = clf.predict(Xte)
            acc = accuracy_score(yte, pred)
            heat[i, j] = acc
            print(f"{layer} t={t}: acc={acc:.4f}")

    fig = plt.figure()
    plt.imshow(heat, aspect="auto")
    plt.xticks(range(len(t_list)), [str(t) for t in t_list])
    plt.yticks(range(len(layers)), layers)
    plt.xlabel("timestep")
    plt.ylabel("layer")
    plt.title("Linear probe accuracy (emotion label)")
    plt.colorbar()
    plt.tight_layout()
    out = "outputs/figures/probe_heatmap.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)

    np.save("outputs/figures/probe_heat.npy", heat)
    print(f"Saved heatmap to {out}")

if __name__ == "__main__":
    main()
