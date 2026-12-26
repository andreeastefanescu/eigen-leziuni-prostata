"""Antrenare + evaluare. Rulare:  python src/antreneaza.py   (~3 minute)

1. pastreaza deoparte 25% dintre pacienti (test);
2. alege k si clasificatorul prin validare incrucisata DOAR pe antrenare;
3. evalueaza o singura data pe test si salveaza modelul;
4. repeta tot pe 20 de impartiri diferite, ca sa vedem cat de stabil e rezultatul.
"""
import json
import os

import numpy as np

from eigen import EigenLeziuni
from evaluare import auc, grupuri_pacienti, interval_bootstrap, masuri

RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMANTA = 2026
VALORI_K = [2, 5, 8, 12, 20, 30, 50]
METODE = ["1-NN", "5-NN", "15-NN", "pseudoinversa"]


def aplica(model, metoda, imagini):
    if metoda == "pseudoinversa":
        return model.scor(imagini)
    return model.scor_knn(imagini, int(metoda.split("-")[0]))


def validare_incrucisata(imagini, y, pacient, rng, repetari=3, parti=5):
    """AUC mediu pentru fiecare (metoda, k); media si pragul se recalculeaza in fiecare pas."""
    total = {(m, k): 0.0 for m in METODE for k in VALORI_K}
    for _ in range(repetari):
        grup = grupuri_pacienti(pacient, y, parti, rng)
        scoruri = {c: np.zeros(len(y)) for c in total}
        for g in range(parti):
            a, v = grup != g, grup == g
            for k in VALORI_K:
                model = EigenLeziuni(k).antreneaza(imagini[a], y[a])
                for m in METODE:
                    scoruri[m, k][v] = aplica(model, m, imagini[v])
        for c in total:
            total[c] += auc(y, scoruri[c]) / repetari
    return total


def experiment(imagini, y, pacient, samanta, repetari=3):
    rng = np.random.default_rng(samanta)
    test = grupuri_pacienti(pacient, y, 4, rng) == 0
    a = ~test
    cv = validare_incrucisata(imagini[a], y[a], pacient[a], rng, repetari)
    k = max(VALORI_K, key=lambda q: cv["pseudoinversa", q])
    model = EigenLeziuni(k).antreneaza(imagini[a], y[a])
    return test, cv, k, model


def scor_simplu(imagini, y, antrenare):
    """Reper fara algebra: media ADC intr-un disc de 5 mm in centrul leziunii."""
    c = np.arange(64) - 31.5
    disc = c[:, None] ** 2 + c[None, :] ** 2 < 8**2
    s = -imagini[:, disc].mean(axis=1) / 255
    ya = y[antrenare]
    return s - (s[antrenare][ya == 1].mean() + s[antrenare][ya == 0].mean()) / 2


def main():
    d = np.load(os.path.join(RADACINA, "date", "leziuni.npz"))
    adc, pacient = d["adc"], d["pacient"]
    y = (d["gleason"] >= 1).astype(int)      # malign = cancer confirmat prin biopsie
    rez = dict(leziuni=len(y), pacienti=len(np.unique(pacient)), maligne=int(y.sum()))

    test, cv, k, model = experiment(adc, y, pacient, SAMANTA)
    a = ~test
    rez.update(k=k, n_antrenare=int(a.sum()), n_test=int(test.sum()),
               maligne_test=int(y[test].sum()), pacienti_test=len(np.unique(pacient[test])),
               varianta_explicata=float((model.s[:k] ** 2).sum() / (model.s**2).sum()),
               cv={f"{m}|{q}": v for (m, q), v in cv.items()})

    # --- testul final ---
    rez["test"] = {}
    k1 = max(VALORI_K, key=lambda q: cv["1-NN", q])
    scoruri = {"pseudoinversa": model.scor(adc[test]),
               "1-NN": EigenLeziuni(k1).antreneaza(adc[a], y[a]).scor_knn(adc[test], 1),
               "media ADC": scor_simplu(adc, y, a)[test]}
    for nume, s in scoruri.items():
        r = masuri(y[test], s)
        r["auc_ic95"] = interval_bootstrap(y[test], s, pacient[test], auc)
        rez["test"][nume] = r
    rez["k_1nn"] = k1

    # --- pragurile pentru "nu seamana cu o leziune prostatica" (din validare, nu din test) ---
    grup = grupuri_pacienti(pacient[a], y[a], 5, np.random.default_rng(SAMANTA))
    dist, vecin = np.zeros(a.sum()), np.zeros(a.sum())
    for g in range(5):
        m = EigenLeziuni(k).antreneaza(adc[a][grup != g], y[a][grup != g])
        dist[grup == g] = m.distanta_subspatiu(adc[a][grup == g])
        vecin[grup == g] = m.distanta_vecin(adc[a][grup == g])
    model.prag_distanta = rez["prag_distanta"] = float(np.percentile(dist, 99))
    model.prag_vecin = rez["prag_vecin"] = float(np.percentile(vecin, 99))
    rez["test_respinse"] = int(model.respinge(adc[test]).sum())

    # --- stabilitate: toata procedura pe 20 de impartiri ---
    linii = []
    for s in range(20):
        t, _, ks, m = experiment(adc, y, pacient, 100 + s, repetari=1)
        r = masuri(y[t], m.scor(adc[t]))
        r1 = masuri(y[t], EigenLeziuni(ks).antreneaza(adc[~t], y[~t]).scor_knn(adc[t], 1))
        r0 = masuri(y[t], scor_simplu(adc, y, ~t)[t])
        linii.append([r["auc"], r["sensibilitate"], r["specificitate"],
                      r["acuratete_echilibrata"], r1["auc"], r1["acuratete_echilibrata"],
                      r0["auc"], r0["acuratete_echilibrata"]])
    nume = ["auc", "sens", "spec", "echil", "auc_1nn", "echil_1nn", "auc_medie", "echil_medie"]
    linii = np.array(linii)
    rez["stabilitate"] = {n: [float(linii[:, i].mean()), float(linii[:, i].std(ddof=1))]
                          for i, n in enumerate(nume)}

    # --- eticheta clinica alternativa: cancer semnificativ (Gleason >= 7) ---
    ys = d["semnificativ"].astype(int)
    t, _, ks, m = experiment(adc, ys, pacient, SAMANTA)
    rez["semnificativ"] = dict(masuri(ys[t], m.scor(adc[t])), k=ks,
                               auc_ic95=interval_bootstrap(ys[t], m.scor(adc[t]), pacient[t], auc))

    aucs = []
    for i in range(20):
        t, _, _, m = experiment(adc, ys, pacient, 100 + i, repetari=1)
        aucs.append(auc(ys[t], m.scor(adc[t])))
    rez["semnificativ"]["auc_20"] = [float(np.mean(aucs)), float(np.std(aucs, ddof=1))]

    model.salveaza(os.path.join(RADACINA, "rezultate", "model.npz"), id_test=d["id"][test])
    with open(os.path.join(RADACINA, "rezultate", "rezultate.json"), "w") as f:
        json.dump(rez, f, indent=1, ensure_ascii=False)

    print(f"{rez['leziuni']} leziuni, {rez['pacienti']} pacienti; k ales = {k}")
    for n, r in rez["test"].items():
        print(f"test {n:14s} AUC={r['auc']:.3f} {np.round(r['auc_ic95'], 2)} "
              f"sens={r['sensibilitate']:.2f} spec={r['specificitate']:.2f} "
              f"echil={r['acuratete_echilibrata']:.2f}")
    print("20 de impartiri:", {n: np.round(v, 3).tolist() for n, v in rez["stabilitate"].items()})


if __name__ == "__main__":
    main()
