"""Tests des fonctions pures de src/jeux.py."""

import numpy as np
import pytest

from src.jeux import (
    coeur_lp,
    dans_coeur,
    shapley_exact,
    shapley_mc,
    shapley_shubik,
    jeu_aeroport,
    jeu_vote,
    jeu_aleatoire_superadditif,
)


def jeu_du_cours(mask):
    valeurs = {
        0b011: 60,
        0b101: 60,
        0b111: 90
    }
    return float(valeurs.get(mask, 0))


def majorite(mask):
    return 1.0 if mask.bit_count() >= 2 else 0.0


# ==================================================
# TESTS DE SHAPLEY
# ==================================================

def test_shapley_exact_jeu_du_cours():
    assert shapley_exact(
        3, jeu_du_cours
    ) == pytest.approx([50, 20, 20])


def test_shapley_mc_approche_exact_et_erreurs_non_negatives():

    phi, erreurs = shapley_mc(
        3, jeu_du_cours, n_perm=20000, seed=0
    )

    assert phi == pytest.approx(
        [50, 20, 20], abs=1.0
    )

    assert np.all(erreurs >= 0)


def test_shapley_mc_reproductible_avec_la_graine():

    phi1, erreurs1 = shapley_mc(
        3, jeu_du_cours, n_perm=500, seed=42
    )

    phi2, erreurs2 = shapley_mc(
        3, jeu_du_cours, n_perm=500, seed=42
    )

    np.testing.assert_array_equal(phi1, phi2)
    np.testing.assert_array_equal(erreurs1, erreurs2)


def test_shapley_mc_rejette_un_nombre_de_permutations_insuffisant():

    with pytest.raises(ValueError, match="K"):
        shapley_mc(
            3, jeu_du_cours, n_perm=1, seed=42
        )


# ==================================================
# TESTS DU COEUR
# ==================================================

def test_coeur_retourne_une_allocation_valide():

    x = coeur_lp(3, jeu_du_cours)

    assert x is not None

    assert np.sum(x) == pytest.approx(90)

    assert dans_coeur(3, jeu_du_cours, x)

    bornes = [(30, 90), (0, 30), (0, 30)]

    for valeur, (minimum, maximum) in zip(x, bornes):
        assert minimum - 1e-9 <= valeur <= maximum + 1e-9


def test_coeur_vide_pour_le_jeu_majoritaire():

    assert coeur_lp(3, majorite) is None


# ==================================================
# TESTS DE SHAPLEY-SHUBIK
# ==================================================

def test_shapley_shubik_vote_pondere():

    indices = shapley_shubik(
        51, [40, 30, 20, 10]
    )

    assert indices == pytest.approx(
        [5 / 12, 1 / 4, 1 / 4, 1 / 12]
    )

    assert np.sum(indices) == pytest.approx(1.0)


def test_shapley_shubik_rejette_les_poids_negatifs():

    with pytest.raises(ValueError, match="monotone"):
        shapley_shubik(3, [4, -2, 1])


def test_shapley_shubik_rejette_un_quota_invalide():

    with pytest.raises(ValueError, match="Quota"):
        shapley_shubik(0, [10, 20, 30])


def test_shapley_shubik_quota_inatteignable():

    indices = shapley_shubik(1000, [40, 30, 20, 10])

    assert indices == pytest.approx([0, 0, 0, 0])

# ==================================================
# TESTS DES NOUVEAUX JEUX DE DONNEES
# ==================================================

def test_jeu_aeroport():

    v = jeu_aeroport([10, 20, 30, 40, 50])

    assert v(0) == 0
    assert v(0b00001) == 10
    assert v(0b00011) == 20
    assert v(0b11111) == 50


def test_coeur_jeu_aeroport():

    v = jeu_aeroport([10, 20, 30, 40, 50])

    x = coeur_lp(5, v, cout=True)

    assert x is not None
    assert np.sum(x) == pytest.approx(50)
    assert dans_coeur(5, v, x, cout=True)


def test_jeu_vote():

    v = jeu_vote(51, [40, 30, 20, 10])

    assert v(0) == 0
    assert v(0b0001) == 0
    assert v(0b0011) == 1
    assert v(0b1111) == 1


def test_jeu_aleatoire_superadditif():

    n = 5

    v = jeu_aleatoire_superadditif(n, seed=42)

    assert v(0) == 0

    for a in range(1 << n):
        for b in range(1 << n):

            if (a & b) == 0:

                assert (
                    v(a | b) + 1e-9 >= v(a) + v(b)
                )


def test_jeu_aleatoire_reproductible():

    v1 = jeu_aleatoire_superadditif(5, seed=42)
    v2 = jeu_aleatoire_superadditif(5, seed=42)

    for mask in range(32):
        assert v1(mask) == v2(mask)