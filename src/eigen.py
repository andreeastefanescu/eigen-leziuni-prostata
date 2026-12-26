"""Matematica proiectului: PCA prin SVD, pseudoinversa, proiectii, Robust PCA.

Singura functie "neagra" folosita este np.linalg.svd. Restul e scris explicit,
cu aceleasi notatii ca in raport (raport/raport.pdf).
"""
import numpy as np

LATURA = 64
SIGMA_PIXELI = 9.0   # largimea ferestrei gaussiene (9 px = 5.6 mm)


def fereastra_gaussiana(latura=LATURA, sigma=SIGMA_PIXELI):
    """Diagonala matricei W: pixelii din centrul leziunii conteaza mai mult."""
    c = np.arange(latura) - (latura - 1) / 2
    y, x = np.meshgrid(c, c, indexing="ij")
    return np.exp(-(x**2 + y**2) / (2 * sigma**2)).ravel()


def pseudoinversa(A, toleranta=1e-10):
    """A+ = V Sigma+ U^T (Curs 9, sectiunea 9.1)."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    inv = np.array([1 / v if v > toleranta * s[0] else 0.0 for v in s])
    return Vt.T @ (inv[:, None] * U.T)


class EigenLeziuni:
    """Algoritmul Eigenfaces, cu leziuni in loc de fete, plus clasificatorul liniar."""

    def __init__(self, k):
        self.k = k
        self.w = fereastra_gaussiana()

    # ---------- partea de PCA ----------
    def pregateste(self, imagini):
        """uint8 (m, 64, 64) -> matricea X in M_{m x 4096}, un rand = o imagine."""
        X = np.asarray(imagini, dtype=float).reshape(-1, LATURA * LATURA) / 255
        return X * self.w

    def antreneaza(self, imagini, y):
        """y = 1 malign, 0 benign."""
        y = np.asarray(y, dtype=int)
        X = self.pregateste(imagini)
        self.mu = X.mean(axis=0)                       # leziunea medie
        U, s, Vt = np.linalg.svd(X - self.mu, full_matrices=False)  # Xc = U S V^T
        k = self.k
        self.s = s
        self.V = Vt[:k].T                              # eigen-leziunile (coloane)
        self.Z = U[:, :k] * s[:k]                      # Z = U_k S_k = Xc V_k
        self.y = y
        # Cele mai mici patrate: alpha = Z+ t, cu t etichetele centrate (Prop. 3 din raport)
        t = y - y.mean()
        self.alpha = (U[:, :k].T @ t) / s[:k]
        self.beta = self.V @ self.alpha                # imaginea discriminanta
        scor = self.Z @ self.alpha
        self.prag = (scor[y == 1].mean() + scor[y == 0].mean()) / 2
        return self

    def proiecteaza(self, imagini):
        """z = V_k^T (x - mu)"""
        return (self.pregateste(imagini) - self.mu) @ self.V

    def reconstruieste(self, z):
        """x^ = mu + V_k z"""
        return self.mu + np.atleast_2d(z) @ self.V.T

    def distanta_subspatiu(self, imagini):
        """d = ||(I - P)(x - mu)||, analogul lui d_face (Curs 9, 9.9)."""
        X = self.pregateste(imagini)
        return np.linalg.norm(X - self.reconstruieste((X - self.mu) @ self.V), axis=1)

    def distanta_vecin(self, imagini):
        """eps_min = min_i ||z - z_i||, distanta de identificare (Curs 9, 9.9)."""
        Zt = self.proiecteaza(imagini)
        return np.sqrt(((Zt[:, None, :] - self.Z[None, :, :]) ** 2).sum(axis=2)).min(axis=1)

    def respinge(self, imagini):
        """True daca imaginea nu seamana cu leziunile din antrenare (regula tripartita).

        Cele doua distante nu prind o imagine complet neagra, asa ca respingem separat
        imaginile aproape uniforme (abatere standard < 5 din 255; in date minimul e 14).
        """
        uniforma = np.asarray(imagini, dtype=float).reshape(len(imagini), -1).std(axis=1) < 5
        return (uniforma | (self.distanta_subspatiu(imagini) > self.prag_distanta)
                | (self.distanta_vecin(imagini) > self.prag_vecin))

    # ---------- clasificare ----------
    def scor(self, imagini):
        """Scor > 0 inseamna verdict malign."""
        return self.proiecteaza(imagini) @ self.alpha - self.prag

    def scor_knn(self, imagini, vecini):
        """Fractia de vecini maligni minus prevalenta (vecini=1: regula din curs)."""
        Zt = self.proiecteaza(imagini)
        d2 = ((Zt[:, None, :] - self.Z[None, :, :]) ** 2).sum(axis=2)
        apropiati = np.argsort(d2, axis=1)[:, :vecini]
        return self.y[apropiati].mean(axis=1) - self.y.mean()

    # ---------- salvare ----------
    def salveaza(self, cale, **extra):
        np.savez_compressed(cale, k=self.k, mu=self.mu, V=self.V, alpha=self.alpha,
                            prag=self.prag, Z=self.Z,
                            prag_distanta=self.prag_distanta, prag_vecin=self.prag_vecin, **extra)

    @classmethod
    def din_fisier(cls, cale):
        d = np.load(cale)
        m = cls(int(d["k"]))
        m.mu, m.V, m.alpha, m.prag = d["mu"], d["V"], d["alpha"], float(d["prag"])
        m.beta = m.V @ m.alpha
        m.Z = d["Z"]
        m.prag_distanta, m.prag_vecin = float(d["prag_distanta"]), float(d["prag_vecin"])
        return m


def robust_pca(A, lam=None, toleranta=1e-7, max_iter=1000):
    """min ||L||_* + lambda ||S||_1, cu A = L + S, prin algoritmul IALM (Curs 9)."""
    m, n = A.shape
    lam = lam or 1 / np.sqrt(max(m, n))
    norma2 = np.linalg.norm(A, 2)
    Y = A / max(norma2, np.abs(A).max() / lam)
    mu, S = 1.25 / norma2, np.zeros_like(A)
    mu_max = mu * 1e7
    for _ in range(max_iter):
        U, s, Vt = np.linalg.svd(A - S + Y / mu, full_matrices=False)
        L = (U * np.maximum(s - 1 / mu, 0)) @ Vt                  # prag pe valori singulare
        R = A - L + Y / mu
        S = np.sign(R) * np.maximum(np.abs(R) - lam / mu, 0)      # prag pe elemente
        rest = A - L - S
        Y = Y + mu * rest
        mu = min(1.5 * mu, mu_max)
        if np.linalg.norm(rest) <= toleranta * np.linalg.norm(A):
            break
    return L, S
