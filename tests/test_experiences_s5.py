"""Tests de experiences_s5.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiences_s5 import experience_erreur, experience_temps, jeu_aleatoire_superadditif


def test_jeu_vide_vaut_zero_et_reproductible():
    v1 = jeu_aleatoire_superadditif(5, seed=1)
    v2 = jeu_aleatoire_superadditif(5, seed=1)
    assert v1(0) == 0
    assert all(v1(m) == v2(m) for m in range(32))


def test_jeu_superadditif():
    v = jeu_aleatoire_superadditif(5, seed=1)
    for s in range(32):
        for t in range(32):
            if s & t == 0:  # coalitions disjointes
                assert v(s | t) >= v(s) + v(t) - 1e-9


def test_erreur_diminue_et_pente_proche_de_moins_un_demi():
    lignes, pente = experience_erreur(n=6, K_list=(10, 100, 1000, 5000), n_graines=10)
    assert lignes[0][1] > lignes[-1][1]
    assert -0.8 < pente < -0.3


def test_temps_forme_correcte():
    lignes = experience_temps(n_list=(4, 6, 8), K=100)
    assert [l[0] for l in lignes] == [4, 6, 8]
    assert all(l[1] >= 0 and l[2] >= 0 for l in lignes)