
import csv
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

# ===================== ADAPTATEUR (à modifier si besoin) =====================
from jeux import shapley_exact, shapley_mc, jeu_aleatoire_superadditif


def exact(n, v):
    """Renvoie phi (tableau de taille n)."""
    return shapley_exact(n, v)              # ou : shapley_exact(v, n)


def mc(n, v, K, seed):
    """Renvoie (phi, erreur_standard)."""
    return shapley_mc(n, v, K, seed)        # ou : shapley_mc(v, n, K, seed)
# =============================================================================

SORTIE = "resultats_s5"
os.makedirs(SORTIE, exist_ok=True)


def experience_erreur(n=10, K_list=(10, 30, 100, 300, 1000, 3000, 10000), n_graines=20, seed_jeu=0):
    """Erreur de Monte-Carlo en fonction du nombre de permutations K, sur n_graines graines."""
    v = jeu_aleatoire_superadditif(n, seed_jeu)
    ref = exact(n, v)
    lignes = []
    for K in K_list:
        erreurs = []
        for g in range(n_graines):
            phi, _ = mc(n, v, K, seed=g)
            erreurs.append(float(np.sqrt(np.mean((phi - ref) ** 2))))   # RMSE sur les joueurs
        lignes.append((K, float(np.mean(erreurs)), float(np.std(erreurs, ddof=1))))
    Ks = np.array([l[0] for l in lignes], float)
    moy = np.array([l[1] for l in lignes])
    pente, ordonnee = np.polyfit(np.log(Ks), np.log(moy), 1)
    with open(f"{SORTIE}/erreur_mc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["K", "erreur_moyenne", "ecart_type_sur_graines"])
        w.writerows(lignes)
    plt.figure(figsize=(6, 4.2))
    plt.errorbar(Ks, moy, yerr=[l[2] for l in lignes], fmt="o-", capsize=3, label="erreur mesurée (20 graines)")
    plt.loglog(Ks, np.exp(ordonnee) * Ks ** pente, "--", label=f"ajustement, pente = {pente:.2f}")
    plt.loglog(Ks, moy[0] * (Ks / Ks[0]) ** -0.5, ":", label="pente théorique -1/2")
    plt.xlabel("nombre de permutations K"); plt.ylabel("erreur RMSE")
    plt.title(f"Erreur de Shapley Monte-Carlo (n = {n})"); plt.legend(); plt.grid(True, which="both", alpha=.3)
    plt.tight_layout(); plt.savefig(f"{SORTIE}/exp_erreur_mc.png", dpi=150); plt.close()
    return lignes, pente


def experience_temps(n_list=(5, 8, 11, 14, 17, 20), K=1000, seed_jeu=0):
    """Temps de calcul exact contre Monte-Carlo pour n de 5 à 20."""
    lignes = []
    for n in n_list:
        v = jeu_aleatoire_superadditif(n, seed_jeu)
        t0 = time.perf_counter(); exact(n, v); t_exact = time.perf_counter() - t0
        t0 = time.perf_counter(); mc(n, v, K, seed=0); t_mc = time.perf_counter() - t0
        lignes.append((n, t_exact, t_mc))
    with open(f"{SORTIE}/temps.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "temps_exact_s", f"temps_mc_K{K}_s"])
        w.writerows(lignes)
    ns = [l[0] for l in lignes]
    plt.figure(figsize=(6, 4.2))
    plt.semilogy(ns, [l[1] for l in lignes], "o-", label="exact (O(2^n))")
    plt.semilogy(ns, [l[2] for l in lignes], "s-", label=f"Monte-Carlo (K = {K})")
    plt.xlabel("nombre de joueurs n"); plt.ylabel("temps (s)")
    plt.title("Temps de calcul : exact contre Monte-Carlo"); plt.legend(); plt.grid(True, which="both", alpha=.3)
    plt.tight_layout(); plt.savefig(f"{SORTIE}/exp_temps.png", dpi=150); plt.close()
    return lignes


def virgule(x, nd=4):
    """Nombre au format français pour LaTeX : 0.5 -> 0{,}5000."""
    return f"{x:.{nd}f}".replace(".", "{,}")


def ecrire_latex_et_markdown(lignes_e, pente, lignes_t, n_jeu, K_temps, n_graines):
    """Écrit les tableaux LaTeX, les valeurs (macros) et un résumé Markdown à partir des vrais résultats."""
    # tableau de l'expérience 1
    with open(f"{SORTIE}/tableau_erreur.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{|r|c|c|}\n\\hline\n")
        f.write("\\textbf{$K$} & \\textbf{Erreur moyenne (RMSE)} & \\textbf{Écart-type (graines)} \\\\\n\\hline\n")
        for K, m, sd in lignes_e:
            f.write(f"{K} & {virgule(m)} & {virgule(sd)} \\\\ \\hline\n")
        f.write("\\end{tabular}\n")
    # tableau de l'expérience 2
    with open(f"{SORTIE}/tableau_temps.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{|r|c|c|}\n\\hline\n")
        f.write("\\textbf{$n$} & \\textbf{Temps exact (s)} & \\textbf{Temps Monte-Carlo (s)} \\\\\n\\hline\n")
        for n, te, tm in lignes_t:
            f.write(f"{n} & {virgule(te)} & {virgule(tm)} \\\\ \\hline\n")
        f.write("\\end{tabular}\n")
    # point de croisement observé et théorique (2^n > K n)
    croisement = next((n for n, te, tm in lignes_t if te > tm), None)
    n_theo = next(n for n in range(2, 60) if 2 ** n > K_temps * n)
    n_max, t_exact_max, t_mc_max = lignes_t[-1]
    with open(f"{SORTIE}/valeurs.tex", "w", encoding="utf-8") as f:
        f.write(f"\\newcommand{{\\penteMC}}{{${virgule(pente, 3).replace('{,}', '{,}')}$}}\n")
        f.write(f"\\newcommand{{\\ecartPente}}{{{virgule(abs(pente + 0.5), 3)}}}\n")
        f.write(f"\\newcommand{{\\nJeuErreur}}{{{n_jeu}}}\n")
        f.write(f"\\newcommand{{\\nGraines}}{{{n_graines}}}\n")
        f.write(f"\\newcommand{{\\KTemps}}{{{K_temps}}}\n")
        f.write(f"\\newcommand{{\\nMaxTemps}}{{{n_max}}}\n")
        f.write(f"\\newcommand{{\\tExactMax}}{{{virgule(t_exact_max)}}}\n")
        f.write(f"\\newcommand{{\\tMCMax}}{{{virgule(t_mc_max)}}}\n")
        f.write(f"\\newcommand{{\\nCroisementObs}}{{{croisement if croisement else 'aucun dans l intervalle'}}}\n")
        f.write(f"\\newcommand{{\\nCroisementTheo}}{{{n_theo}}}\n")
    with open(f"{SORTIE}/resultats_S5.md", "w", encoding="utf-8") as f:
        f.write("# Résultats S5 : expériences de Monte-Carlo\n\n")
        f.write(f"## Expérience 1 : erreur selon K (n = {n_jeu}, {n_graines} graines)\n\n| K | erreur moyenne | écart-type |\n|---|---|---|\n")
        for K, m, sd in lignes_e:
            f.write(f"| {K} | {m:.4f} | {sd:.4f} |\n")
        f.write(f"\nPente log-log mesurée : **{pente:.3f}** (théorie : -0,5, écart {abs(pente + 0.5):.3f}).\n\n")
        f.write(f"## Expérience 2 : temps de calcul (K = {K_temps})\n\n| n | exact (s) | Monte-Carlo (s) |\n|---|---|---|\n")
        for n, te, tm in lignes_t:
            f.write(f"| {n} | {te:.4f} | {tm:.4f} |\n")
        f.write(f"\nPremier n où l'exact devient plus lent que Monte-Carlo : {croisement}. ")
        f.write(f"Croisement théorique (2^n > K n) : n = {n_theo}.\n")


if __name__ == "__main__":
    lignes_e, pente = experience_erreur()
    print("Expérience 1 : erreur MC (n = 10, 20 graines)")
    for K, m, s in lignes_e:
        print(f"  K = {K:>6} : erreur moyenne = {m:.4f}  (écart-type {s:.4f})")
    print(f"  pente log-log mesurée = {pente:.3f}  (théorie : -0.5)")
    lignes_t = experience_temps()
    print("Expérience 2 : temps de calcul")
    for n, te, tm in lignes_t:
        print(f"  n = {n:>2} : exact = {te:8.3f} s   MC = {tm:8.3f} s")
    with open(f"{SORTIE}/resume.txt", "w", encoding="utf-8") as f:
        f.write(f"pente log-log = {pente:.3f}\n")
        for n, te, tm in lignes_t:
            f.write(f"n={n} exact={te:.3f}s mc={tm:.3f}s\n")
    ecrire_latex_et_markdown(lignes_e, pente, lignes_t, n_jeu=10, K_temps=1000, n_graines=20)
    print(f"\nFichiers écrits dans {SORTIE}/ (csv, png, tableau_*.tex, valeurs.tex, resultats_S5.md)")