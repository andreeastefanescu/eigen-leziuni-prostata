"""Pasul 0: din volumele RMN (NIfTI) construim decupaje 64x64 centrate pe leziune.

NU trebuie rulat ca sa functioneze proiectul: rezultatul este deja salvat in
date/leziuni.npz. Scriptul exista ca oricine sa poata reface setul de la zero:

    git clone --depth 1 https://github.com/rcuocolo/PROSTATEx_masks     (~2.5 GB)
    pip install nibabel scipy
    python src/pregatire_date.py PROSTATEx_masks
"""
import csv
import glob
import os
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

LATURA = 64          # pixeli
MM_PE_PIXEL = 0.625  # 64 * 0.625 = 40 mm de tesut in jurul leziunii
ADC_MAX = 3000.0     # fereastra fixa ADC (10^-6 mm^2/s) -> 0..255
RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def incarca(cale):
    """Volum orientat standard; intoarce (date, dimensiunea voxelului in mm)."""
    img = nib.as_closest_canonical(nib.load(cale))
    return np.asarray(img.dataobj, dtype=np.float32), img.header.get_zooms()[:3]


def felie_afisare(volum, k):
    """Sectiunea axiala k, cu anteriorul pacientului sus (conventia radiologica)."""
    return volum[::-1, ::-1, k].T


def la_8_biti(felie, tip):
    """ADC: fereastra fixa (valorile au unitate fizica). T2: percentile pe felie."""
    if tip == "ADC":
        jos, sus = 0.0, ADC_MAX
    else:
        jos, sus = np.percentile(felie, [1, 99])
    return np.clip((felie - jos) / (sus - jos), 0, 1) * 255


def decupeaza(felie, rand, col, mm_rand, mm_col):
    """Decupaj LATURA x LATURA centrat in (rand, col), interpolat biliniar."""
    d = (np.arange(LATURA) - (LATURA - 1) / 2) * MM_PE_PIXEL
    r, c = np.meshgrid(rand + d / mm_rand, col + d / mm_col, indexing="ij")
    return map_coordinates(felie, [r, c], order=1, mode="nearest")


def main(sursa):
    baza = os.path.join(sursa, "Files", "lesions")
    with open(os.path.join(baza, "PROSTATEx_Classes.csv")) as f:
        randuri = list(csv.DictReader(f))
    rez = {k: [] for k in ("adc", "t2", "gleason", "semnificativ", "pacient", "id")}
    for rand in randuri:
        pacient, leziune = rand["ID"].split("_")
        pereche = {}
        for tip in ("ADC", "T2"):
            masti = glob.glob(os.path.join(baza, "Masks", tip, f"{pacient}-{leziune}-*"))
            imagini = glob.glob(os.path.join(baza, "Images", tip, f"{pacient}_*"))
            if len(masti) != 1 or len(imagini) != 1:
                break
            masca, _ = incarca(masti[0])
            volum, mm = incarca(imagini[0])
            if masca.shape != volum.shape or not (masca > 0).any():
                break
            k = int((masca > 0).sum(axis=(0, 1)).argmax())   # sectiunea cu aria maxima
            centru = np.argwhere(felie_afisare(masca, k) > 0).mean(axis=0)
            felie = la_8_biti(felie_afisare(volum, k), tip)
            pereche[tip] = decupeaza(felie, *centru, mm[1], mm[0])
        if len(pereche) < 2:
            print("omis (fisier lipsa sau dimensiuni diferite):", rand["ID"])
            continue
        g = rand["Gleason Grade Group"]
        rez["adc"].append(pereche["ADC"].round().astype(np.uint8))
        rez["t2"].append(pereche["T2"].round().astype(np.uint8))
        rez["gleason"].append(int(g) if g.isdigit() else 0)  # 0 = fara cancer raportat
        rez["semnificativ"].append(rand["Clinically Significant"] == "True")
        rez["pacient"].append(int(pacient.split("-")[1]))
        rez["id"].append(rand["ID"])
    iesire = os.path.join(RADACINA, "date", "leziuni.npz")
    np.savez_compressed(iesire, **{k: np.array(v) for k, v in rez.items()})
    print(len(rez["id"]), "leziuni salvate in", iesire)


if __name__ == "__main__":
    main(sys.argv[1])
