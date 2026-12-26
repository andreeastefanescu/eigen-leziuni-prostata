"""Exporta sectiuni ADC intregi (PNG) pentru demonstratie, doar de la pacienti de TEST.

Alegerea nu e facuta pe ochi: primii 5 pacienti de test cu leziune maligna si primii 5
cu leziune benigna, in ordinea din baza de date. De aceea unele verdicte sunt gresite.
    python src/exporta_exemple.py PROSTATEx_masks
"""
import csv
import glob
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from pregatire_date import MM_PE_PIXEL, RADACINA, felie_afisare, incarca, la_8_biti


def main(sursa):
    baza = os.path.join(sursa, "Files", "lesions")
    d = np.load(os.path.join(RADACINA, "date", "leziuni.npz"))
    test = np.isin(d["id"], np.load(os.path.join(RADACINA, "rezultate", "model.npz"))["id_test"])
    linii, folositi = [], set()
    for clasa, nume in ((1, "malign"), (0, "benign")):
        alese = 0
        for i in np.flatnonzero(test & ((d["gleason"] >= 1) == clasa)):
            if d["pacient"][i] in folositi or alese == 5:
                continue
            folositi.add(d["pacient"][i])
            alese += 1
            pacient, leziune = str(d["id"][i]).split("_")
            masca, _ = incarca(glob.glob(os.path.join(baza, "Masks", "ADC", f"{pacient}-{leziune}-*"))[0])
            volum, mm = incarca(glob.glob(os.path.join(baza, "Images", "ADC", f"{pacient}_*"))[0])
            k = int((masca > 0).sum(axis=(0, 1)).argmax())
            felie = la_8_biti(felie_afisare(volum, k), "ADC")
            r, c = np.argwhere(felie_afisare(masca, k) > 0).mean(axis=0)
            H, Lat = (int(n * m / MM_PE_PIXEL) for n, m in zip(felie.shape, (mm[1], mm[0])))
            rr, cc = np.meshgrid(np.arange(H) * MM_PE_PIXEL / mm[1],
                                 np.arange(Lat) * MM_PE_PIXEL / mm[0], indexing="ij")
            img = map_coordinates(felie, [rr, cc], order=1, mode="nearest").round().astype(np.uint8)
            fisier = f"{pacient}_{leziune}.png"
            Image.fromarray(img).save(os.path.join(RADACINA, "exemple", fisier))
            linii.append([fisier, round(c * mm[0] / MM_PE_PIXEL), round(r * mm[1] / MM_PE_PIXEL),
                          nume, int(d["gleason"][i]) or "-"])
    with open(os.path.join(RADACINA, "exemple", "exemple.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["fisier", "x", "y", "diagnostic_real", "grad_gleason"]] + linii)


if __name__ == "__main__":
    main(sys.argv[1])
