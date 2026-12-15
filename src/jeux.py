"""Fonctions pures pour les jeux coopératifs (sans LangChain).

Conventions :
- Les joueurs sont numérotés 0 à n-1.
- Une coalition est un bitmask (entier) : le bit i vaut 1 si le joueur i
  appartient à la coalition. Le bitmask 0 est la coalition vide.
- v est la fonction caractéristique : v(mask) -> float, avec v(0) = 0.
"""

from math import factorial

import numpy as np
from scipy.optimize import linprog


def _valeurs(n, v):
    """Tableau des v(mask) pour tous les masks de 0 à 2^n - 1."""
    return np.array([float(v(m)) for m in range(1 << n)])


def shapley_exact(n, v):
    """Valeur de Shapley exacte par coalitions (bitmasks).

    Retourne un tableau numpy de taille n avec phi_i pour chaque joueur.
    Coût en O(2^n) : raisonnable jusqu'à n ≈ 20.
    """
    vals = _valeurs(n, v)
    masks = np.arange(1 << n)
    taille = np.array([bin(m).count("1") for m in masks])
    fact = np.array([factorial(k) for k in range(n + 1)], dtype=float)
    phi = np.zeros(n)
    for i in range(n):
        sans_i = masks[(masks >> i) & 1 == 0]
        poids = fact[taille[sans_i]] * fact[n - taille[sans_i] - 1] / fact[n]
        gain = vals[sans_i | (1 << i)] - vals[sans_i]
        phi[i] = np.sum(poids * gain)
    return phi


def shapley_mc(n, v, n_perm, seed):
    """Estimation de Shapley par permutations aléatoires.

    Retourne (phi, erreur_standard), deux tableaux numpy de taille n.
    La graine seed rend le résultat reproductible.
    """
    if n_perm < 2:
        raise ValueError("K doit être supérieur ou égal à 2.")
    
    rng = np.random.default_rng(seed)
    somme = np.zeros(n)
    somme_carres = np.zeros(n)
    for _ in range(n_perm):
        ordre = rng.permutation(n)
        mask = 0
        v_prec = float(v(0))
        for i in ordre:
            mask |= 1 << int(i)
            v_new = float(v(mask))
            contrib = v_new - v_prec
            somme[i] += contrib
            somme_carres[i] += contrib ** 2
            v_prec = v_new
    phi = somme / n_perm
    variance = np.maximum(somme_carres / n_perm - phi ** 2, 0.0)
    erreur = np.sqrt(variance / n_perm)
    return phi, erreur


def coeur_lp(n, v, cout=False):
    """Cherche un point du cœur avec linprog.

    Jeu de gains : somme(x_i) >= v(S).
    Jeu de coûts : somme(x_i) <= v(S).
    Retourne une allocation ou None si le cœur est vide.
    """

    # Masque de la grande coalition
    grande = (1 << n) - 1

    # Stockage des contraintes
    lignes, seconds = [], []

    # Parcours des coalitions non vides et propres
    for mask in range(1, grande):

        # Identification des joueurs de la coalition
        ligne = np.array(
            [(mask >> i) & 1 for i in range(n)],
            dtype=float
        )

        if cout:
            # Contrainte pour un jeu de coûts
            lignes.append(ligne)
            seconds.append(float(v(mask)))
        else:
            # Inversion du signe pour obtenir
            # une contrainte compatible avec linprog
            lignes.append(-ligne)
            seconds.append(-float(v(mask)))

    # Résolution du problème de programmation linéaire
    res = linprog(
        c=np.zeros(n),
        A_ub=np.array(lignes) if lignes else None,
        b_ub=np.array(seconds) if seconds else None,

        # Contrainte d'efficacité : somme(x) = v(N)
        A_eq=np.ones((1, n)),
        b_eq=[float(v(grande))],

        # Variables libres
        bounds=[(None, None)] * n,
        method="highs",
    )

    # Une allocation réalisable existe
    if res.status == 0:
        return res.x

    # Le cœur est vide
    if res.status == 2:
        return None

    # Autre erreur du solveur
    raise RuntimeError(
        f"Échec du solveur linprog "
        f"(statut {res.status}) : {res.message}"
    )
def shapley_shubik(quota, poids):
    """Calcule les indices de pouvoir de Shapley-Shubik."""

    if any(p < 0 for p in poids):
        raise ValueError("Le jeu de vote doit être monotone.")

    if quota <= 0:
        raise ValueError("Quota invalide.")

    # Nombre de joueurs
    n = len(poids)

    # Si le quota est inatteignable,
    # aucun joueur ne possède de pouvoir.
    if quota > sum(poids):
        return np.zeros(n)

    # Construction du jeu de vote pondéré
    v = jeu_vote(quota, poids)

    # Calcul des indices de Shapley-Shubik
    return shapley_exact(n, v)


def dans_coeur(n, v, x, cout=False, tol=1e-9):
    """Vérifie si l'allocation x appartient au cœur du jeu."""
    grande = (1 << n) - 1
    x = np.asarray(x, dtype=float)
    if abs(x.sum() - float(v(grande))) > tol:
        return False
    for mask in range(1, grande):
        part = sum(x[i] for i in range(n) if (mask >> i) & 1)
        if cout and part > float(v(mask)) + tol:
            return False
        if not cout and part < float(v(mask)) - tol:
            return False
    return True


def jeu_depuis_dict(valeurs):
    """Construit v(mask) depuis un dict {frozenset de joueurs 0-indexés: valeur}.

    Les coalitions absentes valent 0.
    """
    def v(mask):
        coalition = frozenset(i for i in range(mask.bit_length()) if (mask >> i) & 1)
        return float(valeurs.get(coalition, 0.0))
    return v
# ==================================================
# PHASE 2 : JEUX DE DONNEES
# ==================================================

def jeu_aeroport(couts):
    """Construit un jeu de coûts aéroportuaires.

    La valeur d'une coalition est le coût maximal
    des types d'avions qui la composent.
    """
    n = len(couts)

    def v(mask):
        if mask == 0:
            return 0.0

        return float(max(
            couts[i] for i in range(n)
            if (mask >> i) & 1
        ))

    return v


def jeu_vote(quota, poids):
    """Construit la fonction caractéristique
    d'un jeu de vote pondéré.
    """
    n = len(poids)

    def v(mask):
        total = sum(
            poids[i] for i in range(n)
            if (mask >> i) & 1
        )

        return 1.0 if total >= quota else 0.0

    return v


def jeu_aleatoire_superadditif(n, seed):
    """Génère un jeu superadditif reproductible.

    La valeur d'une coalition est le carré de
    la somme des poids positifs de ses joueurs.
    """
    rng = np.random.default_rng(seed)
    poids = rng.uniform(1.0, 10.0, size=n)

    def v(mask):
        total = sum(
            poids[i] for i in range(n)
            if (mask >> i) & 1
        )

        return float(total ** 2)

    return v