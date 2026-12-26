"""Verificari numerice ale teoriei din raport.  Rulare: python teste/test_matematica.py"""
import os
import sys

import numpy as np

RADACINA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RADACINA, "src"))
from eigen import EigenLeziuni, pseudoinversa, robust_pca  # noqa: E402

rng = np.random.default_rng(0)


def test_conditiile_penrose():
    A = rng.normal(size=(8, 3)) @ rng.normal(size=(3, 6))          # rang 3, deci nici A^T A nu e inversabila
    P = pseudoinversa(A)
    assert np.allclose(A @ P @ A, A) and np.allclose(P @ A @ P, P)
    assert np.allclose((A @ P).T, A @ P) and np.allclose((P @ A).T, P @ A)


def test_exemplul_3_din_curs():
    A, b = np.array([[1, 1, 0], [0, 1, 1.0]]), np.array([2, 4.0])
    assert np.allclose(pseudoinversa(A) @ b, [0, 2, 2])


def test_eckart_young_mirsky():
    A = rng.normal(size=(30, 20))
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    A5 = U[:, :5] * s[:5] @ Vt[:5]
    assert np.isclose(np.linalg.norm(A - A5), np.sqrt((s[5:] ** 2).sum()))
    assert np.isclose(np.linalg.norm(A - A5, 2), s[5])


def _model():
    d = np.load(os.path.join(RADACINA, "date", "leziuni.npz"))
    y = (d["gleason"] >= 1).astype(int)
    return d["adc"], y, EigenLeziuni(5).antreneaza(d["adc"], y)


def test_proiector_si_clasificator():
    adc, y, m = _model()
    assert np.allclose(m.V.T @ m.V, np.eye(5))                      # baza ortonormala
    assert np.allclose(pseudoinversa(m.V), m.V.T)                   # V_k^+ = V_k^T
    # Propozitia 3: beta = (Xc^(k))^+ t, calculat pe doua cai diferite
    Xk = m.Z @ m.V.T
    assert np.allclose(pseudoinversa(Xk) @ (y - y.mean()), m.beta)
    # Pitagora: ||phi||^2 = ||z||^2 + d^2
    phi = m.pregateste(adc[:3]) - m.mu
    assert np.allclose((phi**2).sum(1), (m.proiecteaza(adc[:3])**2).sum(1) + m.distanta_subspatiu(adc[:3])**2)


def test_robust_pca():
    L0 = rng.normal(size=(60, 3)) @ rng.normal(size=(3, 60))
    S0 = np.where(rng.random((60, 60)) < 0.05, rng.choice([-10.0, 10.0], (60, 60)), 0)
    L, S = robust_pca(L0 + S0)
    assert np.linalg.norm(L - L0) / np.linalg.norm(L0) < 1e-3


def test_respingere():
    m = EigenLeziuni.din_fisier(os.path.join(RADACINA, "rezultate", "model.npz"))
    assert m.respinge(np.zeros((1, 64, 64)))[0]
    assert m.respinge(rng.integers(0, 256, (5, 64, 64))).all()


if __name__ == "__main__":
    for nume, f in list(globals().items()):
        if nume.startswith("test_"):
            f()
            print("ok ", nume)
