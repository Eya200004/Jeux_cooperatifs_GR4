import json

from langchain_core.tools import tool
from .jeux import shapley_exact, shapley_mc, coeur_lp, shapley_shubik


N_MAX_EXACT = 20
N_MAX_COEUR = 15
N_MAX_VOTE = 20
N_PERM_MAX = 100_000


def _json(data):
    """Convertit les résultats en JSON."""
    return json.dumps(data, ensure_ascii=False)

def _entier(x, defaut):
    """Convertit en entier ; si le modèle envoie None, 'None' ou du texte, rend la valeur par défaut."""
    try:
        return int(x)
    except (TypeError, ValueError):
        return defaut


def _construire_v(joueurs, v):
    """Convertit les coalitions en masques binaires."""
    if not isinstance(joueurs, list) or not joueurs:
        raise ValueError("La liste des joueurs doit être non vide.")

    noms = [str(joueur) for joueur in joueurs]

    if len(set(noms)) != len(noms):
        raise ValueError("La liste contient des joueurs en double.")

    index = {nom: i for i, nom in enumerate(noms)}

    if not isinstance(v, dict):
        raise ValueError("La fonction caractéristique doit être un dictionnaire.")

    valeurs = {0: 0.0}

    for coalition, valeur in v.items():
        if coalition == "" or coalition is None:
            masque = 0
        else:
            membres = [x.strip() for x in str(coalition).split(",")]

            if len(set(membres)) != len(membres):
                raise ValueError(f"Joueur répété dans la coalition : {coalition}")

            inconnus = [x for x in membres if x not in index]

            if inconnus:
                raise ValueError(
                    f"Joueur(s) inconnu(s) dans {coalition} : {inconnus}"
                )

            masque = 0
            for nom in membres:
                masque |= 1 << index[nom]

        valeurs[masque] = float(valeur)

    # IMPORTANT : les fonctions de jeux.py attendent une fonction v(m),
    # et non un dictionnaire.
    def fonction_caracteristique(masque):
        return valeurs.get(masque, 0.0)

    return noms, fonction_caracteristique


@tool
def coeur(joueurs: list[str], v: dict[str, float]) -> str:
    """Verifie si le coeur d'un jeu cooperatif est non vide et donne une allocation.
    joueurs : liste des joueurs, par exemple ["1", "2", "3"].
    v : valeurs des coalitions, cles en texte, par exemple
    {"1,2": 60, "1,3": 60, "2,3": 0, "1,2,3": 90}. Une coalition absente vaut 0.
    Renvoie coeur_vide (true/false) et une allocation du coeur si elle existe."""
    try:
        n = len(joueurs)

        if n == 0:
            return _json({"erreur": "Il faut au moins un joueur."})

        if n > N_MAX_COEUR:
            return _json({
                "erreur": f"n = {n} dépasse le plafond du cœur ({N_MAX_COEUR})."
            })

        noms, fonction_v = _construire_v(joueurs, v)

        allocation = coeur_lp(n, fonction_v)

        if allocation is None:
            return _json({
                "coeur_vide": True,
                "allocation": None
            })

        return _json({
            "coeur_vide": False,
            "allocation": {
                noms[i]: round(float(allocation[i]), 6)
                for i in range(n)
            }
        })

    except (ValueError, TypeError, KeyError) as e:
        return _json({"erreur": str(e)})


@tool
def shapley_vote(quota: float, poids: list[float]) -> str:
    """Calcule les indices de pouvoir de Shapley-Shubik d'un vote pondere.
    quota : nombre de voix necessaires pour gagner.
    poids : liste des voix de chaque joueur, par exemple [40, 30, 20, 10].
    Renvoie la part des ordres ou chaque joueur est pivot (somme = 1)."""
    try:
        if not poids:
            return _json({"erreur": "La liste des poids est vide."})

        if len(poids) > N_MAX_VOTE:
            return _json({
                "erreur": f"n = {len(poids)} dépasse le plafond ({N_MAX_VOTE})."
            })

        quota = float(quota)
        poids = [float(p) for p in poids]

        if quota <= 0:
            return _json({"erreur": "Le quota doit être positif."})

        if any(p < 0 for p in poids):
            return _json({"erreur": "Les poids doivent être positifs ou nuls."})

        indices = shapley_shubik(quota, poids)

        return _json({
            "indices": [
                round(float(indice), 6)
                for indice in indices
            ]
        })

    except (ValueError, TypeError) as e:
        return _json({"erreur": str(e)})


@tool
def valeur_shapley(
    joueurs: list[str],
    v: dict[str, float],
    methode: str = "exact",
    n_perm: int | str | None = 2000,
    seed: int | str | None = 0
) -> str:
    """Calcule la valeur de Shapley d'un jeu cooperatif.
    joueurs : liste des joueurs, par exemple ["1", "2", "3"].
    v : valeurs des coalitions, cles en texte, par exemple {"1,2": 60}.
    methode : "exact" (par defaut) ou "mc" (estimation Monte-Carlo).
    n_perm : entier, nombre de permutations pour "mc" (defaut 2000, maximum 100000).
    seed : entier, graine aleatoire pour "mc" (defaut 0)."""
    try:
        n = len(joueurs)

        if n == 0:
            return _json({"erreur": "Il faut au moins un joueur."})

        methode = str(methode).strip().lower()

        if methode in ("exacte", "exact"):
            methode = "exact"
        elif methode in ("monte-carlo", "montecarlo", "mc"):
            methode = "mc"

        n_perm = min(_entier(n_perm, 2000), N_PERM_MAX)
        seed = _entier(seed, 0)

        noms, fonction_v = _construire_v(joueurs, v)

        if methode == "exact":
            if n > N_MAX_EXACT:
                return _json({
                    "erreur": f"n = {n} dépasse le plafond {N_MAX_EXACT}."
                })

            phi = shapley_exact(n, fonction_v)

            return _json({
                "shapley": {
                    noms[i]: round(float(phi[i]), 6)
                    for i in range(n)
                }
            })

        if methode == "mc":
            if n_perm < 2:
                return _json({
                    "erreur": "n_perm doit être supérieur ou égal à 2."
                })

            phi, err = shapley_mc(n, fonction_v, n_perm, seed)

            return _json({
                "shapley": {
                    noms[i]: round(float(phi[i]), 6)
                    for i in range(n)
                },
                "erreur_standard": {
                    noms[i]: round(float(err[i]), 6)
                    for i in range(n)
                }
            })

        return _json({
            "erreur": "Méthode inconnue : choisir exact ou mc."
        })

    except (ValueError, TypeError, KeyError) as e:
        return _json({"erreur": str(e)})


OUTILS = [
    coeur,
    shapley_vote,
    valeur_shapley
]