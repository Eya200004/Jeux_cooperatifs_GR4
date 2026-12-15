"""Experiences sur les jeux cooperatifs - S3 et S4.

Experience 1 : erreur Monte-Carlo selon le nombre
de permutations, sur 20 graines.

Experience 2 : comparaison des temps de calcul
exact et Monte-Carlo pour n = 5 a 20.
"""

import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

from src.jeux import (
    shapley_exact,
    shapley_mc,
    jeu_aleatoire_superadditif,
)


# Dossier de sauvegarde des resultats
DOSSIER = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "resultats_quant_s4"
)


# ==================================================
# EXPERIENCE 1 : ERREUR MONTE-CARLO
# ==================================================

def experience_erreur_mc(
    n=8,
    permutations=(100, 300, 1000, 3000, 10000),
    nb_graines=20
):
    """Mesure l'erreur MC par rapport a Shapley exacte."""

    # Meme jeu pour toutes les repetitions
    v = jeu_aleatoire_superadditif(n, seed=42)

    # Valeur exacte de reference
    phi_exact = shapley_exact(n, v)

    resultats = []

    print("\n===== EXPERIENCE 1 : ERREUR MC =====")

    for k in permutations:

        erreurs = []

        # Repetition sur 20 graines differentes
        for seed in range(nb_graines):

            phi_mc, _ = shapley_mc(n, v, k, seed)

            # Erreur quadratique moyenne
            rmse = np.sqrt(
                np.mean((phi_mc - phi_exact) ** 2)
            )

            erreurs.append(rmse)

        erreur_moyenne = float(np.mean(erreurs))
        ecart_type = float(np.std(erreurs, ddof=1))

        resultats.append({
            "permutations": k,
            "erreur_moyenne": erreur_moyenne,
            "ecart_type": ecart_type,
            "nb_graines": nb_graines
        })

        print(
            f"K = {k:5d} | "
            f"Erreur moyenne = {erreur_moyenne:.6f} | "
            f"Ecart-type = {ecart_type:.6f}"
        )

    # Estimation de la pente en echelle log-log
    ks = np.array([
        r["permutations"] for r in resultats
    ])

    erreurs = np.array([
        r["erreur_moyenne"] for r in resultats
    ])

    pente, intercept = np.polyfit(
        np.log(ks),
        np.log(erreurs),
        1
    )

    print(f"\nPente experimentale : {pente:.4f}")
    print("Pente theorique : -0.5")

    return resultats, pente


# ==================================================
# EXPERIENCE 2 : TEMPS DE CALCUL
# ==================================================

def experience_temps(
    n_min=5,
    n_max=20,
    n_perm=2000
):
    """Compare les temps exact et Monte-Carlo."""

    resultats = []

    print("\n===== EXPERIENCE 2 : TEMPS =====")

    for n in range(n_min, n_max + 1):

        v = jeu_aleatoire_superadditif(n, seed=42)

        # Chronometrage de la methode exacte
        debut = perf_counter()

        shapley_exact(n, v)

        temps_exact = perf_counter() - debut

        # Chronometrage de Monte-Carlo
        debut = perf_counter()

        shapley_mc(n, v, n_perm, seed=42)

        temps_mc = perf_counter() - debut

        resultats.append({
            "n": n,
            "temps_exact": temps_exact,
            "temps_mc": temps_mc,
            "n_perm": n_perm
        })

        print(
            f"n = {n:2d} | "
            f"Exact = {temps_exact:.6f} s | "
            f"MC = {temps_mc:.6f} s",
            flush=True
        )

    return resultats


# ==================================================
# SAUVEGARDE DES TABLEAUX CSV
# ==================================================

def sauvegarder_csv(resultats, nom):

    DOSSIER.mkdir(parents=True, exist_ok=True)

    chemin = DOSSIER / nom

    with open(
        chemin,
        "w",
        newline="",
        encoding="utf-8"
    ) as fichier:

        writer = csv.DictWriter(
            fichier,
            fieldnames=list(resultats[0].keys())
        )

        writer.writeheader()
        writer.writerows(resultats)

    print(f"Tableau sauvegarde : {chemin}")


# ==================================================
# GRAPHIQUE 1 : ERREUR MONTE-CARLO
# ==================================================

def graphique_erreur(resultats, pente):

    ks = np.array([
        r["permutations"] for r in resultats
    ])

    erreurs = np.array([
        r["erreur_moyenne"] for r in resultats
    ])

    # Courbe theorique proportionnelle a K^(-1/2)
    reference = erreurs[0] * (ks / ks[0]) ** (-0.5)

    plt.figure(figsize=(9, 6))

    plt.loglog(
        ks,
        erreurs,
        "o-",
        label=f"Erreur MC (pente = {pente:.3f})"
    )

    plt.loglog(
        ks,
        reference,
        "--",
        label="Reference theorique : pente -0.5"
    )

    plt.xlabel("Nombre de permutations K")
    plt.ylabel("Erreur moyenne RMSE")
    plt.title("Convergence de Shapley Monte-Carlo")

    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        DOSSIER / "erreur_mc.png",
        dpi=200
    )

    plt.close()


# ==================================================
# GRAPHIQUE 2 : TEMPS DE CALCUL
# ==================================================

def graphique_temps(resultats):

    joueurs = [r["n"] for r in resultats]

    exact = [
        r["temps_exact"] for r in resultats
    ]

    mc = [
        r["temps_mc"] for r in resultats
    ]

    plt.figure(figsize=(9, 6))

    plt.semilogy(
        joueurs,
        exact,
        "o-",
        label="Shapley exacte"
    )

    plt.semilogy(
        joueurs,
        mc,
        "s-",
        label="Monte-Carlo"
    )

    plt.xlabel("Nombre de joueurs")
    plt.ylabel("Temps de calcul (secondes)")
    plt.title("Comparaison Exact vs Monte-Carlo")

    plt.xticks(joueurs)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        DOSSIER / "temps_calcul.png",
        dpi=200
    )

    plt.close()


# ==================================================
# PROGRAMME PRINCIPAL
# ==================================================

def main():

    DOSSIER.mkdir(parents=True, exist_ok=True)

    erreurs, pente = experience_erreur_mc()

    sauvegarder_csv(
        erreurs,
        "erreur_mc.csv"
    )

    graphique_erreur(erreurs, pente)

    temps = experience_temps()

    sauvegarder_csv(
        temps,
        "temps_calcul.csv"
    )

    graphique_temps(temps)

    print("\n===== EXPERIENCES TERMINEES =====")
    print(f"Resultats disponibles dans : {DOSSIER}")


if __name__ == "__main__":
    main()