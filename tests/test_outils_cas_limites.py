"""Tests des outils @tool sur le jeu des essais de l'agent et sur des cas limites.

Étiquette « scripté » : aucun LLM n'est utilisé, les outils sont appelés
directement avec .invoke(). Ces tests ne dépendent que de l'interface des
outils (noms et arguments), pas de la signature interne de jeux.py.
"""
import json
import os
import sys

import pytest

RACINE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "src"))
pytest.importorskip("langchain_core")
try:
    from src.outils_cooperatifs import coeur, shapley_vote, valeur_shapley
except ImportError:
    from outils_cooperatifs import coeur, shapley_vote, valeur_shapley

# Jeu additif des essais de l'agent (Khaoula) : v(S) = somme des v(i)
ADDITIF = {"A": 10, "B": 20, "C": 30, "A,B": 30, "A,C": 40, "B,C": 50, "A,B,C": 60}
JOUEURS = ["A", "B", "C"]


def _lire(resultat, cles):
    """Renvoie la première clé trouvée dans le JSON, sinon échoue avec un message clair."""
    r = json.loads(resultat)
    for c in cles:
        if c in r:
            return r[c]
    pytest.fail(f"Clé attendue parmi {cles}, trouvé {list(r)} (adapter le test)")


# ---------- Jeu additif : résultats vérifiés à la main ----------
def test_shapley_jeu_additif():
    phi = _lire(valeur_shapley.invoke({"joueurs": JOUEURS, "v": ADDITIF}), ["shapley", "valeurs"])
    assert phi["A"] == pytest.approx(10)
    assert phi["B"] == pytest.approx(20)
    assert phi["C"] == pytest.approx(30)


def test_shapley_arguments_en_chaines():
    # Observé au test 1 : le modèle envoie n_perm='1000' et seed='42' en chaînes
    r = valeur_shapley.invoke({"joueurs": JOUEURS, "v": ADDITIF,
                               "methode": "exact", "n_perm": "1000", "seed": "42"})
    assert "erreur" not in json.loads(r)


def test_coeur_jeu_additif_point_unique():
    """Jeu additif : le cœur est réduit au point (10, 20, 30).

    Accepte les deux formats de sortie de l'outil : une allocation, ou des
    bornes {minimum, maximum} par joueur (qui doivent alors être égales).
    """
    r = json.loads(coeur.invoke({"joueurs": JOUEURS, "v": ADDITIF}))
    attendu = {"A": 10, "B": 20, "C": 30}
    if "allocation" in r:
        for j, val in attendu.items():
            assert r["allocation"][j] == pytest.approx(val)
    elif "bornes" in r:
        for j, val in attendu.items():
            assert r["bornes"][j]["minimum"] == pytest.approx(val)
            assert r["bornes"][j]["maximum"] == pytest.approx(val)
    else:
        pytest.fail(f"Format de sortie inconnu : {list(r)}")


# ---------- Shapley-Shubik : cas limites ----------
def test_vote_conseil_du_test_3():
    r = json.loads(shapley_vote.invoke({"quota": 51, "poids": [40, 30, 20, 10]}))
    assert r["indices"] == pytest.approx([5 / 12, 1 / 4, 1 / 4, 1 / 12], abs=1e-5)
    assert sum(r["indices"]) == pytest.approx(1.0, abs=1e-5)


def test_vote_quota_inatteignable():
    r = json.loads(shapley_vote.invoke({"quota": 1000, "poids": [40, 30, 20, 10]}))
    assert r["indices"] == pytest.approx([0, 0, 0, 0])


def test_vote_joueur_dictateur():
    r = json.loads(shapley_vote.invoke({"quota": 51, "poids": [51, 10, 10]}))
    assert r["indices"] == pytest.approx([1, 0, 0])


def test_vote_poids_nul():
    r = json.loads(shapley_vote.invoke({"quota": 2, "poids": [1, 1, 0]}))
    assert r["indices"][2] == pytest.approx(0.0)
    assert sum(r["indices"]) == pytest.approx(1.0, abs=1e-5)


def test_vote_symetrie():
    r = json.loads(shapley_vote.invoke({"quota": 2, "poids": [1, 1, 1]}))
    assert r["indices"] == pytest.approx([1 / 3] * 3, abs=1e-5)


# ---------- Cœur vide et erreurs ----------
def test_coeur_vide_majorite_simple():
    v = {"1,2": 1, "1,3": 1, "2,3": 1, "1,2,3": 1}
    r = json.loads(coeur.invoke({"joueurs": ["1", "2", "3"], "v": v}))
    assert r.get("coeur_vide") is True


def test_joueur_inconnu_rejete():
    """Un joueur inconnu ne doit pas être accepté en silence :
    soit une exception ValueError, soit un JSON contenant « erreur »."""
    try:
        r = coeur.invoke({"joueurs": JOUEURS, "v": {"A,Z": 5}})
    except ValueError:
        return
    assert "erreur" in json.loads(r)