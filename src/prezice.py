"""Verdict benign / malign pentru o imagine alb-negru (harta ADC dintr-un RMN de prostata).

    python src/prezice.py exemple/NUME.png                  -> se deschide imaginea, dai click pe leziune
    python src/prezice.py exemple/NUME.png --x 205 --y 130  -> fara fereastra
    python src/prezice.py --exemple                         -> ruleaza toate exemplele

ATENTIE: proiect didactic. Nu este dispozitiv medical si nu pune diagnostice.
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image

from eigen import LATURA, EigenLeziuni

RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MM_MODEL = 0.625


def citeste(cale):
    return np.asarray(Image.open(cale).convert("L"), dtype=float)


def decupeaza(img, x, y, mm):
    """Decupaj 64x64 (40x40 mm) centrat in (x, y), interpolare biliniara."""
    d = (np.arange(LATURA) - (LATURA - 1) / 2) * MM_MODEL / mm
    r = np.clip(y + d, 0, img.shape[0] - 1)
    c = np.clip(x + d, 0, img.shape[1] - 1)
    r0, c0 = np.minimum(r.astype(int), img.shape[0] - 2), np.minimum(c.astype(int), img.shape[1] - 2)
    fr, fc = (r - r0)[:, None], (c - c0)[None, :]
    g = lambda a, b: img[np.ix_(r0 + a, c0 + b)]
    return ((1 - fr) * (1 - fc) * g(0, 0) + (1 - fr) * fc * g(0, 1)
            + fr * (1 - fc) * g(1, 0) + fr * fc * g(1, 1))


def verdict(model, decupaj):
    x = decupaj[None]
    if model.respinge(x)[0]:
        return "RESPINS", None
    s = float(model.scor(x)[0])
    return ("MALIGN" if s > 0 else "BENIGN"), s


def deseneaza(plt, img, x, y, mm, text):
    L = LATURA * MM_MODEL / mm
    plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.gca().add_patch(plt.Rectangle((x - L / 2, y - L / 2), L, L, fill=False, ec="#f47230", lw=2))
    plt.title(text)
    plt.axis("off")


def main(argumente=None):
    p = argparse.ArgumentParser(description="Verdict benign/malign cu eigen-leziuni (proiect didactic)")
    p.add_argument("imagine", nargs="?")
    p.add_argument("--x", type=float, help="coloana centrului leziunii, in pixeli")
    p.add_argument("--y", type=float, help="randul centrului leziunii, in pixeli")
    p.add_argument("--mm", type=float, default=MM_MODEL, help="cati mm are un pixel (implicit 0.625)")
    p.add_argument("--salveaza", help="salveaza o figura cu verdictul (ex: rezultat.png)")
    p.add_argument("--exemple", action="store_true", help="ruleaza toate imaginile din exemple/")
    a = p.parse_args(argumente)
    model = EigenLeziuni.din_fisier(os.path.join(RADACINA, "rezultate", "model.npz"))

    if a.exemple:
        corecte = total = 0
        with open(os.path.join(RADACINA, "exemple", "exemple.csv")) as f:
            for e in csv.DictReader(f):
                img = citeste(os.path.join(RADACINA, "exemple", e["fisier"]))
                v, s = verdict(model, decupeaza(img, float(e["x"]), float(e["y"]), MM_MODEL))
                ok = v.lower() == e["diagnostic_real"]
                corecte, total = corecte + ok, total + 1
                scor = "" if s is None else f"scor {s:+.2f}"
                print(f"{e['fisier']:28s} verdict: {v:8s} {scor:11s}  real: {e['diagnostic_real']:7s}"
                      f" {'corect' if ok else 'GRESIT'}")
        print(f"\n{corecte} din {total} corecte")
        return
    if not a.imagine:
        p.error("lipseste imaginea (sau foloseste --exemple)")

    img = citeste(a.imagine)
    fereastra = False
    if img.shape == (LATURA, LATURA):
        x = y = (LATURA - 1) / 2                      # e deja un decupaj
    elif a.x is not None and a.y is not None:
        x, y = a.x, a.y
        if not (0 <= x < img.shape[1] and 0 <= y < img.shape[0]):
            p.error("punctul (x, y) este in afara imaginii")
    else:
        import matplotlib.pyplot as plt
        fereastra = True
        plt.imshow(img, cmap="gray", vmin=0, vmax=255)
        plt.title("Dă click pe centrul leziunii")
        plt.axis("off")
        puncte = plt.ginput(1, timeout=0)
        if not puncte:
            p.error("nu ai ales niciun punct")
        x, y = puncte[0]
        plt.clf()

    v, s = verdict(model, decupeaza(img, x, y, a.mm))
    if v == "RESPINS":
        text = "RESPINS: imaginea nu seamănă cu leziunile din antrenare"
    else:
        text = f"Verdict: {v}  (scor {s:+.2f}, prag 0)"
    print(text)
    print("Proiect didactic: verdictul greseste des si nu inlocuieste medicul sau biopsia.")
    if fereastra or a.salveaza:
        import matplotlib.pyplot as plt
        deseneaza(plt, img, x, y, a.mm, text)
        if a.salveaza:
            plt.savefig(a.salveaza, dpi=150, bbox_inches="tight")
        if fereastra:
            plt.show()


if __name__ == "__main__":
    main()
