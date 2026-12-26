# Eigen-leziuni: de la recunoaștere facială la leziuni prostatice

Algoritmul **eigenfaces** (SVD + PCA + pseudoinversa Moore–Penrose, Cursul 9) aplicat pe imagini RMN alb-negru ale prostatei. Primește o imagine și poziția unei leziuni și răspunde **BENIGN** sau **MALIGN**.

Proiect la Algebra liniară pentru inteligență artificială, CSIE, ASE București. Teoria și demonstrațiile sunt în [`raport/raport.pdf`](raport/raport.pdf).

> **Proiect didactic, nu instrument medical.** Greșește des (vezi rezultatele) și nu înlocuiește medicul sau biopsia.

![Eigen-leziunile](rezultate/fig_eigenleziuni.png)

## Rulare

Ai nevoie de Python 3.10 sau mai nou.

```bash
pip install -r requirements.txt

python src/prezice.py --exemple                              # verdict pentru cele 10 imagini de probă
python src/prezice.py exemple/ProstateX-0001_Finding1.png    # se deschide imaginea: dai click pe leziune
python src/prezice.py exemple/ProstateX-0001_Finding1.png --x 111 --y 201   # același lucru, fără click
```

Coordonatele leziunilor din imaginile de probă sunt în `exemple/exemple.csv`.

Pentru o imagine proprie: trebuie să fie o **hartă ADC** (nu radiografie, CT sau T2), cu valorile 0–3000 ·10⁻⁶ mm²/s trecute liniar în 0–255. Dacă un pixel nu are 0,625 mm, adaugă `--mm`, de exemplu `--mm 2`.

Refacerea rezultatelor:

```bash
python src/antreneaza.py          # antrenare și evaluare, câteva minute
python src/analiza.py             # figuri, test cu permutări, Robust PCA
python teste/test_matematica.py   # verifică numeric teoremele din raport
```

## Cum funcționează

1. Fiecare leziune devine un vector din R⁴⁰⁹⁶ (decupaj de 40×40 mm, 64×64 pixeli, ponderat spre centru).
2. Se scade leziunea medie μ și se calculează SVD: `Xc = U Σ Vᵀ`. Primele k coloane ale lui V sunt *eigen-leziunile*.
3. Leziunea nouă se proiectează: `z = Vkᵀ (x − μ)`.
4. Scorul este `αᵀz − prag`, unde `α = Z⁺t` este soluția de cele mai mici pătrate dată de pseudoinversă. Scor pozitiv înseamnă MALIGN.
5. Imaginile prea diferite de cele din antrenare sunt respinse, ca „non-fețele” din curs.

## Rezultate

299 de leziuni, 200 de pacienți; pacienții din test nu apar la antrenare.

| Metoda | AUC, test unic (73 leziuni) | AUC, 20 de împărțiri |
|---|---|---|
| PCA + pseudoinversă (k = 5) | 0,77 [0,65; 0,88] | 0,81 ± 0,07 |
| PCA + 1-NN (regula din curs) | 0,66 [0,55; 0,77] | 0,67 ± 0,06 |
| Reper: media ADC în centru | 0,75 [0,63; 0,87] | 0,82 ± 0,05 |

Pe testul unic modelul găsește 20 din 26 de leziuni maligne și recunoaște 23 din 47 benigne. PCA nu depășește reperul simplu, pentru că prima eigen-leziune măsoară practic același lucru: cât de întunecat este centrul. Din cele 10 imagini de probă (primii pacienți de test, nu aleși după rezultat), 6 sunt clasificate corect.

## Structura

```
src/eigen.py             matematica: PCA prin SVD, pseudoinversa, clasificatorul, Robust PCA
src/evaluare.py          împărțirea pe pacienți, AUC, sensibilitate, specificitate
src/antreneaza.py        alegerea lui k, antrenarea, testul
src/analiza.py           figurile și analiza modurilor singulare
src/prezice.py           programul de verdict
src/pregatire_date.py    cum au fost obținute datele (opțional, descarcă ~2,5 GB)
src/exporta_exemple.py   cum au fost exportate imaginile de probă (opțional)
date/leziuni.npz         cele 299 de decupaje ADC și T2, cu etichete
exemple/                 10 secțiuni ADC de la pacienți de test
rezultate/               modelul, cifrele și figurile
raport/                  raportul PDF și sursa LaTeX (se compilează cu XeLaTeX)
teste/                   verificări numerice
```

## Datele și licența lor

Imaginile provin din **PROSTATEx**, prin depozitul [rcuocolo/PROSTATEx_masks](https://github.com/rcuocolo/PROSTATEx_masks), licență [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modificări față de original: decupare, reeșantionare, conversie la 8 biți.

- R. Cuocolo et al., *Quality control and whole-gland, zonal and lesion annotations for the PROSTATEx challenge public dataset*, Eur. J. Radiol., 2021. https://doi.org/10.1016/j.ejrad.2021.109647
- G. Litjens et al., *ProstateX Challenge data*, The Cancer Imaging Archive, 2017. https://doi.org/10.7937/K9TCIA.2017.MURS5CL
- G. Litjens et al., *Computer-aided detection of prostate cancer in MRI*, IEEE Trans. Med. Imaging 33, 2014. https://doi.org/10.1109/TMI.2014.2303821

„Malign” înseamnă cancer confirmat prin biopsie (ISUP 1–5). „Benign” înseamnă fără cancer raportat; multe dintre aceste leziuni nu au fost biopsiate.
