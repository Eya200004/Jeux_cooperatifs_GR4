# Résultats expérimentaux — Semaines 3 et 4

**Responsable de la réalisation : Khaoula**  
**Rôle : Quant / Python — remplacement de Mouad**

## 1. Fonctions coopératives

- Finalisation et documentation de `coeur_lp`.
- Finalisation de `shapley_shubik`.
- Ajout du jeu aéroport.
- Ajout du jeu de vote pondéré.
- Ajout du jeu aléatoire superadditif reproductible.

## 2. Convergence de Monte-Carlo

L'expérience a été réalisée sur un jeu de 8 joueurs avec 20 graines aléatoires pour chaque nombre de permutations.

| Permutations | Erreur moyenne |
|---:|---:|
| 100 | 22,899834 |
| 300 | 12,816182 |
| 1 000 | 6,673526 |
| 3 000 | 3,741540 |
| 10 000 | 2,315208 |

La pente expérimentale obtenue est de −0,5048, très proche de la pente théorique de −0,5.

Les résultats sont cohérents avec la convergence théorique de la méthode Monte-Carlo.

## 3. Comparaison des performances

Les méthodes exacte et Monte-Carlo ont été comparées pour un nombre de joueurs allant de 5 à 20, avec 2 000 permutations pour Monte-Carlo.

Pour 20 joueurs :

- Méthode exacte : 6,790421 secondes.
- Monte-Carlo : 0,251223 seconde.
- Accélération observée : environ 27 fois.

Monte-Carlo devient plus rapide à partir de 16 joueurs dans cette expérience.

Les mesures ont été réalisées une seule fois par configuration. Des répétitions supplémentaires permettront de consolider les résultats en S5.

## 4. Validation

Les tests unitaires ont été adaptés aux signatures actuelles des fonctions.

Résultat final : 37 tests réussis, aucun échec et 13 avertissements non bloquants.

La fonction `coeur_lp` retourne actuellement une allocation réalisable. Le calcul des bornes individuelles reste à vérifier par rapport au cahier des charges.

## 5. Reproduction des expériences

Depuis la racine du projet :

```bash
python -m src.experiences
python -m pytest tests -q
```

## 6. Livrables

- `src/jeux.py`
- `src/experiences.py`
- `tests/test_jeux.py`
- `erreur_mc.csv`
- `erreur_mc.png`
- `temps_calcul.csv`
- `temps_calcul.png`
- Captures de validation et des expériences.

Ces éléments permettront la poursuite des travaux expérimentaux par Aya en semaine 5.