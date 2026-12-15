"""Tests des outils @tool avec .invoke(), sans LLM (étiquette « scripté »).

La partie « faux modèle » simule un LLM : elle prouve que la mécanique
(bon outil, bons arguments) fonctionne, jamais la qualité d'un vrai modèle.
"""
import json
import os
import sys

import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("langchain_core")
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.outils_cooperatifs import coeur, shapley_vote, valeur_shapley, OUTILS

COURS = {"1,2": 60, "1,3": 60, "2,3": 0, "1,2,3": 90}
MAJORITE = {"1,2": 1, "1,3": 1, "2,3": 1, "1,2,3": 1}


# ---------------- Outils appelés directement avec .invoke() ----------------

def test_valeur_shapley_exact():
    r = json.loads(valeur_shapley.invoke({"joueurs": ["1", "2", "3"], "v": COURS}))
    assert r["shapley"] == {"1": 50.0, "2": 20.0, "3": 20.0}


def test_valeur_shapley_mc():
    r = json.loads(valeur_shapley.invoke(
        {"joueurs": ["1", "2", "3"], "v": COURS, "methode": "mc", "n_perm": 5000, "seed": 0}))
    assert abs(r["shapley"]["1"] - 50) < 2
    assert "erreur_standard" in r


def test_valeur_shapley_mc_entiers_envoyes_en_texte():
    """Le modèle envoie parfois n_perm et seed en chaînes : l'outil doit les accepter."""
    r = json.loads(valeur_shapley.invoke(
        {"joueurs": ["1", "2", "3"], "v": COURS, "methode": "mc", "n_perm": "5000", "seed": "1"}))
    assert abs(r["shapley"]["1"] - 50) < 2


def test_coeur_non_vide():
    r = json.loads(coeur.invoke({"joueurs": ["1", "2", "3"], "v": COURS}))
    assert r["coeur_vide"] is False
    x = r["allocation"]
    assert sum(x.values()) == pytest.approx(90)
    assert x["1"] + x["2"] >= 60 - 1e-6
    assert x["1"] + x["3"] >= 60 - 1e-6


def test_coeur_vide_majorite():
    r = json.loads(coeur.invoke({"joueurs": ["1", "2", "3"], "v": MAJORITE}))
    assert r["coeur_vide"] is True


def test_shapley_vote():
    r = json.loads(shapley_vote.invoke({"quota": 51, "poids": [40, 30, 20, 10]}))
    assert r["indices"] == pytest.approx([5 / 12, 1 / 4, 1 / 4, 1 / 12], abs=1e-5)


def test_plafond_n():
    r = json.loads(shapley_vote.invoke({"quota": 11, "poids": [1] * 21}))
    assert "erreur" in r


def test_joueur_inconnu():
    r = json.loads(coeur.invoke({"joueurs": ["1", "2"], "v": {"1,9": 5}}))
    assert "erreur" in r
    assert "inconnu" in r["erreur"]


# ---------------- Boucle agent avec FAUX MODÈLE (scripté) ----------------

class FauxModele:
    """Modèle scripté : 1re réponse = appel d'outil, 2e réponse = texte final."""

    def __init__(self, nom_outil, arguments, texte_final):
        self.nom_outil = nom_outil
        self.arguments = arguments
        self.texte_final = texte_final
        self.etape = 0

    def invoke(self, messages):
        self.etape += 1
        if self.etape == 1:
            return AIMessage(content="", tool_calls=[
                {"name": self.nom_outil, "args": self.arguments, "id": "appel_1"}
            ])
        return AIMessage(content=self.texte_final)


def boucle_agent(modele, outils, question):
    """Boucle minimale : le modèle demande un outil, on l'exécute, on rend le résultat."""
    outils_par_nom = {o.name: o for o in outils}
    messages = [HumanMessage(content=question)]
    appels = []
    reponse = modele.invoke(messages)
    while reponse.tool_calls:
        messages.append(reponse)
        for appel in reponse.tool_calls:
            resultat = outils_par_nom[appel["name"]].invoke(appel["args"])
            appels.append((appel["name"], appel["args"], resultat))
            messages.append(ToolMessage(content=str(resultat), tool_call_id=appel["id"]))
        reponse = modele.invoke(messages)
    return reponse.content, appels


def test_faux_modele_appelle_shapley_vote():
    args = {"quota": 51, "poids": [40, 30, 20, 10]}
    faux = FauxModele("shapley_vote", args, "Indices calcules (scripte).")
    texte, appels = boucle_agent(faux, OUTILS, "Indices de pouvoir ?")
    assert appels[0][0] == "shapley_vote"
    assert appels[0][1] == args
    sortie = json.loads(appels[0][2])
    assert sortie["indices"] == pytest.approx([5 / 12, 1 / 4, 1 / 4, 1 / 12], abs=1e-5)
    assert texte == "Indices calcules (scripte)."


def test_faux_modele_appelle_valeur_shapley_du_cours():
    args = {"joueurs": ["1", "2", "3"], "v": COURS}
    faux = FauxModele("valeur_shapley", args, "Shapley (50, 20, 20) (scripte).")
    _, appels = boucle_agent(faux, OUTILS, "Valeur de Shapley du jeu du cours ?")
    assert appels[0][0] == "valeur_shapley"
    sortie = json.loads(appels[0][2])
    assert sortie["shapley"] == {"1": 50.0, "2": 20.0, "3": 20.0}


def test_faux_modele_coeur_vide_majorite():
    args = {"joueurs": ["1", "2", "3"], "v": MAJORITE}
    faux = FauxModele("coeur", args, "Coeur vide (scripte).")
    _, appels = boucle_agent(faux, OUTILS, "Le coeur est-il vide ?")
    assert appels[0][0] == "coeur"
    assert json.loads(appels[0][2])["coeur_vide"] is True


def test_faux_modele_monte_carlo_avec_entiers_en_texte():
    args = {"joueurs": ["1", "2", "3"], "v": COURS,
            "methode": "mc", "n_perm": "5000", "seed": "1"}
    faux = FauxModele("valeur_shapley", args, "Monte-Carlo (scripte).")
    _, appels = boucle_agent(faux, OUTILS, "Shapley par Monte-Carlo ?")
    sortie = json.loads(appels[0][2])
    assert abs(sortie["shapley"]["1"] - 50) < 2

def test_valeur_shapley_none_envoye_en_texte():
    """Cas réel observé avec Ollama : n_perm et seed arrivent sous la forme 'None'."""
    r = json.loads(valeur_shapley.invoke({
        "joueurs": ["A", "B", "C"],
        "v": {"A": 10, "B": 20, "C": 30, "A,B": 30, "A,C": 40, "B,C": 50, "A,B,C": 60},
        "methode": "exact", "n_perm": "None", "seed": "None"}))
    assert r["shapley"] == {"A": 10.0, "B": 20.0, "C": 30.0}