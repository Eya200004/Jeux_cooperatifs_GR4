"""Tests de l'étude de cas S6 (partage d'un coût, jeu de l'aéroport)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from etude_cas_s6 import SCENARIOS, etude_cas, partages


def shapley_aeroport(couts):
    """Formule connue : coûts triés, chaque tranche de coût est partagée entre ceux qui l'utilisent."""
    ordre = np.argsort(couts, kind="stable")
    c = np.array(couts, float)[ordre]
    n = len(c)
    phi = np.zeros(n)
    prec = 0.0
    for k in range(n):
        tranche = (c[k] - prec) / (n - k)
        phi[k:] += tranche
        prec = c[k]
    res = np.zeros(n)
    res[ordre] = phi
    return res


@pytest.mark.parametrize("nom", list(SCENARIOS))
def test_shapley_egal_a_la_formule_connue(nom):
    couts = SCENARIOS[nom]
    _, _, regles = partages(couts)
    assert regles["Shapley"] == pytest.approx(shapley_aeroport(couts))


@pytest.mark.parametrize("nom", list(SCENARIOS))
def test_toutes_les_regles_sont_efficaces(nom):
    _, total, lignes = etude_cas(nom, SCENARIOS[nom])
    for l in lignes:
        assert l["somme"] == pytest.approx(total)


@pytest.mark.parametrize("nom", list(SCENARIOS))
def test_shapley_est_dans_le_coeur(nom):
    _, _, lignes = etude_cas(nom, SCENARIOS[nom])
    shap = next(l for l in lignes if l["regle"] == "Shapley")
    assert shap["dans_le_coeur"] is True


def test_proportionnel_hors_du_coeur_quand_un_acteur_est_tres_couteux():
    _, _, lignes = etude_cas("B_un_gros", SCENARIOS["B_un_gros"])
    prop = next(l for l in lignes if l["regle"] == "Proportionnel")
    assert prop["dans_le_coeur"] is False
    assert prop["exces_max"] > 0