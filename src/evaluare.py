"""Impartirea pe pacienti si masurile de performanta."""
import numpy as np


def grupuri_pacienti(pacient, y, parti, rng):
    """Imparte PACIENTII (nu imaginile) in `parti` grupuri echilibrate.

    Doua leziuni ale aceluiasi om nu ajung niciodata si in antrenare, si in test;
    altfel rezultatul ar fi umflat artificial.
    """
    ids = np.unique(pacient)
    are_malign = np.array([y[pacient == p].max() for p in ids])
    grup = np.zeros(len(pacient), dtype=int)
    for clasa in (0, 1):
        for i, p in enumerate(rng.permutation(ids[are_malign == clasa])):
            grup[pacient == p] = i % parti
    return grup


def auc(y, scor):
    """Probabilitatea ca o leziune maligna sa aiba scor mai mare decat una benigna."""
    a, b = scor[y == 1][:, None], scor[y == 0][None, :]
    return float(((a > b) + 0.5 * (a == b)).mean())


def masuri(y, scor):
    p = scor > 0
    vp, fn = int((p & (y == 1)).sum()), int((~p & (y == 1)).sum())
    vn, fp = int((~p & (y == 0)).sum()), int((p & (y == 0)).sum())
    sens, spec = vp / (vp + fn), vn / (vn + fp)
    return dict(VP=vp, FN=fn, VN=vn, FP=fp, sensibilitate=sens, specificitate=spec,
                acuratete=(vp + vn) / len(y), acuratete_echilibrata=(sens + spec) / 2,
                auc=auc(y, scor))


def interval_bootstrap(y, scor, pacient, functie, B=2000, rng=None):
    """Interval de incredere 95%, reesantionand pacienti."""
    rng = rng or np.random.default_rng(0)
    ids = np.unique(pacient)
    pozitii = {p: np.flatnonzero(pacient == p) for p in ids}
    valori = []
    for _ in range(B):
        idx = np.concatenate([pozitii[p] for p in rng.choice(ids, len(ids))])
        if 0 < y[idx].sum() < len(idx):
            valori.append(functie(y[idx], scor[idx]))
    return [float(v) for v in np.percentile(valori, [2.5, 97.5])]
