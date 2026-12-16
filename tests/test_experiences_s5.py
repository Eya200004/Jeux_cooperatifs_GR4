
"""Tests des experiences S5 : validation et isolation des resultats."""

import csv
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import experiences_s5 as exp

from experiences_s5 import (
    experience_erreur,
    experience_temps,
    jeu_aleatoire_superadditif,
    ecrire_latex_et_markdown,
    virgule,
)


# ============================================================
# ISOLATION DES RESULTATS
# ============================================================

@pytest.fixture(autouse=True)
def isoler_resultats(tmp_path, monkeypatch):
    """Evite d'ecraser les vrais resultats experimentaux."""
    dossier = tmp_path / "resultats_tests"
    dossier.mkdir()

    monkeypatch.setattr(exp, "SORTIE", str(dossier))

    return dossier


# ============================================================
# TESTS EXISTANTS D'AYA
# ============================================================

def test_jeu_vide_vaut_zero_et_reproductible():
    v1 = jeu_aleatoire_superadditif(5, seed=1)
    v2 = jeu_aleatoire_superadditif(5, seed=1)

    assert v1(0) == 0
    assert all(v1(m) == v2(m) for m in range(32))


def test_jeu_superadditif():
    v = jeu_aleatoire_superadditif(5, seed=1)

    for s in range(32):
        for t in range(32):
            if s & t == 0:
                assert v(s | t) >= v(s) + v(t) - 1e-9


def test_erreur_diminue_et_pente_proche_de_moins_un_demi():
    lignes, pente = experience_erreur(
        n=6,
        K_list=(10, 100, 1000, 5000),
        n_graines=10,
    )

    assert lignes[0][1] > lignes[-1][1]
    assert -0.8 < pente < -0.3


def test_temps_forme_correcte():
    lignes = experience_temps(
        n_list=(4, 6, 8),
        K=100,
    )

    assert [l[0] for l in lignes] == [4, 6, 8]
    assert all(l[1] >= 0 and l[2] >= 0 for l in lignes)


# ============================================================
# NOUVEAUX TESTS - KHAOULA - S5
# ============================================================

def test_experience_erreur_reproductible():
    """Les memes graines donnent les memes resultats."""

    parametres = {
        "n": 5,
        "K_list": (20, 100, 300),
        "n_graines": 4,
        "seed_jeu": 42,
    }

    lignes1, pente1 = experience_erreur(**parametres)
    lignes2, pente2 = experience_erreur(**parametres)

    assert lignes1 == lignes2
    assert pente1 == pytest.approx(pente2)


def test_erreurs_et_ecarts_types_valides():
    """Les erreurs et ecarts-types doivent etre finis et positifs."""

    lignes, pente = experience_erreur(
        n=5,
        K_list=(20, 100, 300),
        n_graines=4,
    )

    for K, moyenne, ecart_type in lignes:
        assert K > 0
        assert math.isfinite(moyenne)
        assert math.isfinite(ecart_type)
        assert moyenne >= 0
        assert ecart_type >= 0

    assert math.isfinite(pente)


def test_nombre_permutations_respecte():
    """Les valeurs de K sont conservees dans les resultats."""

    valeurs_K = (20, 50, 100)

    lignes, _ = experience_erreur(
        n=5,
        K_list=valeurs_K,
        n_graines=3,
    )

    assert len(lignes) == len(valeurs_K)
    assert [ligne[0] for ligne in lignes] == list(valeurs_K)


def test_nombre_graines_respecte(monkeypatch):
    """Verifie les appels Monte-Carlo pour chaque graine."""

    appels = []
    mc_original = exp.mc

    def mc_surveille(n, v, K, seed):
        appels.append((K, seed))
        return mc_original(n, v, K, seed)

    monkeypatch.setattr(exp, "mc", mc_surveille)

    experience_erreur(
        n=5,
        K_list=(20, 100),
        n_graines=20,
    )

    assert len(appels) == 40

    assert appels == [
        (K, seed)
        for K in (20, 100)
        for seed in range(20)
    ]


def test_csv_erreur_mc(isoler_resultats):
    """Verifie le fichier CSV de l'experience d'erreur."""

    lignes, _ = experience_erreur(
        n=5,
        K_list=(20, 100),
        n_graines=3,
    )

    fichier = isoler_resultats / "erreur_mc.csv"

    assert fichier.exists()

    with fichier.open(encoding="utf-8", newline="") as f:
        lecteur = csv.DictReader(f)
        contenu = list(lecteur)

        assert lecteur.fieldnames == [
            "K",
            "erreur_moyenne",
            "ecart_type_sur_graines",
        ]

    assert len(contenu) == len(lignes)

    for ligne_csv, ligne in zip(contenu, lignes):
        assert int(ligne_csv["K"]) == ligne[0]
        assert float(ligne_csv["erreur_moyenne"]) == pytest.approx(ligne[1])
        assert float(ligne_csv["ecart_type_sur_graines"]) == pytest.approx(ligne[2])


def test_csv_temps_calcul(isoler_resultats):
    """Verifie les colonnes et les valeurs du CSV des temps."""

    lignes = experience_temps(
        n_list=(4, 5, 6),
        K=50,
    )

    fichier = isoler_resultats / "temps.csv"

    assert fichier.exists()

    with fichier.open(encoding="utf-8", newline="") as f:
        lecteur = csv.DictReader(f)
        contenu = list(lecteur)

        assert lecteur.fieldnames == [
            "n",
            "temps_exact_s",
            "temps_mc_K50_s",
        ]

    assert len(contenu) == len(lignes)

    for ligne_csv, ligne in zip(contenu, lignes):
        assert int(ligne_csv["n"]) == ligne[0]
        assert float(ligne_csv["temps_exact_s"]) == pytest.approx(ligne[1])
        assert float(ligne_csv["temps_mc_K50_s"]) == pytest.approx(ligne[2])


def test_generation_graphiques(isoler_resultats):
    """Verifie la creation des deux graphiques PNG."""

    experience_erreur(
        n=5,
        K_list=(20, 100),
        n_graines=3,
    )

    experience_temps(
        n_list=(4, 5),
        K=50,
    )

    for nom in ("exp_erreur_mc.png", "exp_temps.png"):
        fichier = isoler_resultats / nom

        assert fichier.exists()
        assert fichier.stat().st_size > 0

        with fichier.open("rb") as f:
            assert f.read(8) == b"\x89PNG\r\n\x1a\n"


def test_generation_latex_markdown(isoler_resultats):
    """Verifie les livrables destines au rapport."""

    lignes_e = [
        (100, 10.0, 2.0),
        (1000, 3.0, 0.5),
    ]

    lignes_t = [
        (5, 0.01, 0.02),
        (10, 0.20, 0.05),
    ]

    ecrire_latex_et_markdown(
        lignes_e,
        -0.502,
        lignes_t,
        n_jeu=5,
        K_temps=100,
        n_graines=20,
    )

    fichiers = [
        "tableau_erreur.tex",
        "tableau_temps.tex",
        "valeurs.tex",
        "resultats_S5.md",
    ]

    for nom in fichiers:
        fichier = isoler_resultats / nom

        assert fichier.exists()
        assert fichier.stat().st_size > 0

    contenu = (
        isoler_resultats / "resultats_S5.md"
    ).read_text(encoding="utf-8")

    assert "-0.502" in contenu

    macros = (
        isoler_resultats / "valeurs.tex"
    ).read_text(encoding="utf-8")

    assert r"\newcommand{\penteMC}" in macros


def test_formatage_latex():
    """Verifie le format decimal francais."""

    assert virgule(0.5) == "0{,}5000"
    assert virgule(-0.502, 3) == "-0{,}502"
    assert virgule(1.25, 2) == "1{,}25"
