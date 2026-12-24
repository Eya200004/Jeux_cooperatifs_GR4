"""Étude de cas S6 : partage d'un coût entre 5 acteurs (jeu de l'aéroport).

On compare trois règles de partage : Shapley, proportionnel aux coûts individuels
et égalitaire, et on regarde si chacune appartient au cœur (jeu de coûts :
aucune coalition ne doit payer plus que son coût autonome v(S)).

Lancer depuis la racine du dépôt :  python etude_cas_s6.py
Sorties dans resultats_s6/ : CSV et tableaux LaTeX.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from jeux import shapley_exact, dans_coeur, jeu_aeroport   # adapter si la signature diffère

SORTIE = "resultats_s6"
os.makedirs(SORTIE, exist_ok=True)

SCENARIOS = {
    "A_croissants": (10, 20, 30, 40, 50),   # coûts régulièrement croissants
    "B_un_gros": (5, 5, 5, 5, 100),         # un acteur très coûteux
}


def exces_max(n, v, x):
    """Plus grand dépassement x(S) - v(S) sur les coalitions (jeu de coûts) ; <= 0 si dans le cœur."""
    grande = (1 << n) - 1
    pire = -np.inf
    for mask in range(1, grande):
        part = sum(x[i] for i in range(n) if (mask >> i) & 1)
        pire = max(pire, part - v(mask))
    return float(pire)


def partages(couts):
    """Renvoie {règle: allocation} pour un jeu de l'aéroport."""
    n = len(couts)
    v = jeu_aeroport(couts)
    total = v((1 << n) - 1)
    c = np.array(couts, dtype=float)
    return n, v, {
        "Shapley": shapley_exact(n, v),
        "Proportionnel": c / c.sum() * total,
        "Égalitaire": np.full(n, total / n),
    }


def etude_cas(nom, couts):
    n, v, regles = partages(couts)
    total = v((1 << n) - 1)
    lignes = []
    for regle, x in regles.items():
        lignes.append({
            "scenario": nom, "regle": regle,
            "parts": [round(float(a), 4) for a in x],
            "somme": round(float(x.sum()), 4),
            "dans_le_coeur": dans_coeur(n, v, x, cout=True),
            "exces_max": round(exces_max(n, v, x), 4),
        })
    return couts, total, lignes


def virgule(x, nd=2):
    return f"{x:.{nd}f}".replace(".", "{,}")


if __name__ == "__main__":
    toutes = []
    for nom, couts in SCENARIOS.items():
        couts, total, lignes = etude_cas(nom, couts)
        toutes += lignes
        print(f"\nScénario {nom} : coûts autonomes {couts}, coût commun v(N) = {total:.0f}, "
              f"économie = {sum(couts) - total:.0f}")
        for l in lignes:
            ok = "oui" if l["dans_le_coeur"] else "NON"
            print(f"  {l['regle']:<14} parts = {l['parts']}  somme = {l['somme']}  "
                  f"dans le cœur : {ok}  (excès max {l['exces_max']})")
        # tableau LaTeX
        with open(f"{SORTIE}/tableau_{nom}.tex", "w", encoding="utf-8") as f:
            f.write("\\begin{tabular}{|l|" + "r|" * len(couts) + "c|r|}\n\\hline\n")
            f.write("\\textbf{Règle} & " + " & ".join(f"\\textbf{{$x_{i+1}$}}" for i in range(len(couts)))
                    + " & \\textbf{Dans le c\\oe ur} & \\textbf{Excès max} \\\\\n\\hline\n")
            f.write("Coût autonome & " + " & ".join(str(c) for c in couts) + " & -- & -- \\\\\n\\hline\n")
            for l in lignes:
                f.write(f"{l['regle']} & " + " & ".join(virgule(p) for p in l["parts"])
                        + f" & {'oui' if l['dans_le_coeur'] else 'non'} & {virgule(l['exces_max'])} \\\\\n\\hline\n")
            f.write("\\end{tabular}\n")
    with open(f"{SORTIE}/etude_cas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "regle", "parts", "somme", "dans_le_coeur", "exces_max"])
        for l in toutes:
            w.writerow([l["scenario"], l["regle"], l["parts"], l["somme"], l["dans_le_coeur"], l["exces_max"]])
    print(f"\nFichiers écrits dans {SORTIE}/")