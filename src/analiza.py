"""Analiza exploratorie + figurile raportului. Rulare dupa antreneaza.py.

Raspunde, pe date reale, la doua intrebari din tema de cercetare a Cursului 9:
  - exista moduri singulare asociate cancerului? (test cu permutari)
  - componenta rara S din Robust PCA evidentiaza leziunile maligne?
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eigen import EigenLeziuni, robust_pca
from evaluare import auc, grupuri_pacienti

RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REZ = os.path.join(RADACINA, "rezultate")
ALBASTRU, PORTOCALIU, VERDE, GRI = "#257de0", "#f47230", "#00b894", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.titlesize": 9, "legend.frameon": False})


def salveaza(fig, nume):
    fig.savefig(os.path.join(REZ, nume), dpi=200, bbox_inches="tight")
    plt.close(fig)


def arata(ax, img, titlu="", **kw):
    ax.imshow(np.asarray(img).reshape(64, 64), cmap=kw.pop("cmap", "gray"), **kw)
    ax.set_title(titlu)
    ax.axis("off")


def moduri(U, y, permutari=5000):
    """Corelatia |r_i| dintre fiecare mod singular si eticheta; p corectat (statistica maxim)."""
    rng = np.random.default_rng(0)
    t = (y - y.mean()) / np.linalg.norm(y - y.mean())
    r = U.T @ t
    maxime = np.array([np.abs(U.T @ rng.permutation(t)).max() for _ in range(permutari)])
    p = (1 + (maxime[:, None] >= np.abs(r)).sum(axis=0)) / (permutari + 1)
    return r, p


def main():
    d = np.load(os.path.join(RADACINA, "date", "leziuni.npz"))
    adc, pacient = d["adc"], d["pacient"]
    y = (d["gleason"] >= 1).astype(int)
    with open(os.path.join(REZ, "rezultate.json")) as f:
        rez = json.load(f)
    a = ~np.isin(d["id"], np.load(os.path.join(REZ, "model.npz"))["id_test"])
    k = rez["k"]
    model = EigenLeziuni(k).antreneaza(adc[a], y[a])
    s = model.s

    # Fig. 1: exemple si imaginile medii ale claselor
    fig, ax = plt.subplots(2, 6, figsize=(7.2, 2.7))
    for r, (c, nume) in enumerate(((0, "benign"), (1, "malign"))):
        for j, i in enumerate(np.flatnonzero(a & (y == c))[:5]):
            arata(ax[r, j], adc[i], nume, vmin=0, vmax=200)
        arata(ax[r, 5], adc[a & (y == c)].mean(axis=0), f"media: {nume}", vmin=0, vmax=130)
    salveaza(fig, "fig_exemple.png")

    # Fig. 2: leziunea medie, eigen-leziunile, imaginea discriminanta
    fig, ax = plt.subplots(1, k + 2, figsize=(7.2, 1.5))
    arata(ax[0], model.mu, "media $\\mu$")
    for i in range(k):
        v = model.V[:, i] * np.sign(model.alpha[i])      # semnul lui v_i e arbitrar
        arata(ax[i + 1], v, f"$v_{i+1}$ ({s[i]**2/(s**2).sum():.0%})", cmap="RdBu_r",
              vmin=-np.abs(v).max(), vmax=np.abs(v).max())
    m = np.abs(model.beta).max()
    arata(ax[-1], model.beta, "$\\beta$", cmap="RdBu_r", vmin=-m, vmax=m)
    salveaza(fig, "fig_eigenleziuni.png")

    # Fig. 3: spectrul + AUC in functie de k
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ev = (s**2).cumsum() / (s**2).sum()
    ax[0].plot(range(1, 41), ev[:40] * 100, color=ALBASTRU, lw=2)
    ax[0].plot([k], [ev[k - 1] * 100], "o", color=ALBASTRU, ms=7)
    ax[0].annotate(f"k = {k}: {ev[k-1]:.0%}", (k, ev[k - 1] * 100), (k + 3, ev[k - 1] * 100 - 6))
    ax[0].set(xlabel="k", ylabel="varianță explicată (%)", ylim=(0, 102), title="Spectrul datelor")
    ks = sorted({int(c.split("|")[1]) for c in rez["cv"]})
    for m, c in (("pseudoinversa", ALBASTRU), ("15-NN", VERDE), ("1-NN", PORTOCALIU)):
        ax[1].plot(ks, [rez["cv"][f"{m}|{q}"] for q in ks], "-o", color=c, lw=2, ms=4, label=m)
    ax[1].set(xlabel="k", ylabel="AUC (validare)", ylim=(0.5, 0.9), title="Alegerea lui k și a clasificatorului")
    ax[1].legend(ncol=3, loc="upper center", fontsize=8, columnspacing=1, handlelength=1.4)
    for x in ax:
        x.grid(axis="y", color="#e5e5e5", lw=0.6)
        x.set_axisbelow(True)
    fig.tight_layout()
    salveaza(fig, "fig_alegere_k.png")

    # Fig. 4: reconstructia in functie de rang
    ex = np.flatnonzero(~a & (y == 1))[0]
    x = model.pregateste(adc[ex:ex + 1])
    fig, ax = plt.subplots(1, 6, figsize=(7.2, 1.55))
    arata(ax[0], x, "original (W x)")
    for j, q in enumerate((1, 5, 20, 50, 150)):
        m = EigenLeziuni(q).antreneaza(adc[a], y[a])
        xr = m.reconstruieste(m.proiecteaza(adc[ex:ex + 1]))
        arata(ax[j + 1], xr, f"k={q}, er. {np.linalg.norm(x-xr)/np.linalg.norm(x):.0%}",
              vmin=x.min(), vmax=x.max())
    salveaza(fig, "fig_reconstructie.png")

    # Fig. 5: scorurile pe test
    test = ~a
    sc = model.scor(adc[test])
    fig, ax = plt.subplots(figsize=(7.2, 1.7))
    rng = np.random.default_rng(1)
    for c, (nume, cul) in enumerate((("benign", ALBASTRU), ("malign", PORTOCALIU))):
        q = sc[y[test] == c]
        ax.scatter(q, c + rng.uniform(-0.22, 0.22, len(q)), s=26, color=cul, edgecolor="white", lw=0.7)
    ax.axvline(0, color=GRI, lw=1, ls="--")
    ax.set(yticks=[0, 1], yticklabels=["benign (real)", "malign (real)"], ylim=(-0.5, 1.5),
           xlabel="scor   (stânga pragului: verdict benign; dreapta: verdict malign)")
    salveaza(fig, "fig_scoruri_test.png")

    # Fig. 6: |corelatia| fiecarui mod singular cu diagnosticul
    X = model.pregateste(adc[a])
    U = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)[0][:, :20]
    r, p = moduri(U, y[a])
    fig, ax = plt.subplots(figsize=(7.2, 2.1))
    ax.bar(range(1, 21), np.abs(r), color=[ALBASTRU if q < 0.05 else "#c4c4c4" for q in p], width=0.7)
    ax.set(xlabel="modul singular i", ylabel="|corelația|", xticks=range(1, 21))
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ALBASTRU), plt.Rectangle((0, 0), 1, 1, color="#c4c4c4")],
              labels=["p corectat < 0,05", "nesemnificativ"])
    salveaza(fig, "fig_moduri.png")

    # Fig. 7: Robust PCA pe fiecare decupaj
    c = np.arange(64) - 31.5
    disc = c[:, None] ** 2 + c[None, :] ** 2 < 8**2
    scor_S, ultim = np.zeros(len(y)), None
    ranguri = []
    for i in range(len(y)):
        L, S = robust_pca(adc[i] / 255.0)
        scor_S[i] = -S[disc].mean()              # leziune inchisa la culoare -> S negativ
        ranguri.append(np.linalg.matrix_rank(L, tol=1e-3 * np.linalg.norm(L, 2)))
        if i == ex:
            ultim = (L, S)
    fig, ax = plt.subplots(1, 3, figsize=(4.6, 1.7))
    arata(ax[0], adc[ex], "A (malign)")
    arata(ax[1], ultim[0], "L (rang redus)")
    m = np.abs(ultim[1]).max()
    arata(ax[2], ultim[1], "S (rară)", cmap="RdBu_r", vmin=-m, vmax=m)
    salveaza(fig, "fig_rpca.png")

    # Respingerea imaginilor care nu sunt leziuni prostatice
    rng = np.random.default_rng(3)
    zgomot = rng.integers(0, 256, (100, 64, 64))
    tabla = (np.indices((64, 64)).sum(axis=0) // 8 % 2 * 255)[None]
    t2 = d["t2"][test]
    model.prag_distanta, model.prag_vecin = rez["prag_distanta"], rez["prag_vecin"]

    def resp(im):
        return float(model.respinge(im).mean())

    rez["analiza"] = dict(
        moduri_r=r.tolist(), moduri_p=p.tolist(), rpca_auc=auc(y, scor_S),
        rpca_rang_median=float(np.median(ranguri)),
        respins=dict(zgomot=resp(zgomot), tabla=resp(tabla), T2=resp(t2), ADC_test=resp(adc[test]),
                     negru=resp(np.zeros((1, 64, 64))), alb=resp(np.full((1, 64, 64), 255))),
        corelatie_z1_medie=float(np.corrcoef(model.Z[:, 0], adc[a][:, disc].mean(axis=1))[0, 1]),
        exemplu=str(d["id"][ex]))
    with open(os.path.join(REZ, "rezultate.json"), "w") as f:
        json.dump(rez, f, indent=1, ensure_ascii=False)
    print(json.dumps(rez["analiza"], indent=1))


if __name__ == "__main__":
    main()
