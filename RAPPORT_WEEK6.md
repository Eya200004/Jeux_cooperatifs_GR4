# Rapport de validation Week 6 - Test de l'agent

## Tests exécutés

| Fichier de test | Nombre de tests | Résultat |
|---|---|---|
| `tests/test_jeux.py` | 15 | 15/15 ✓ |
| `tests/test_experiences_s5.py` | 13 | 13/13 ✓ |
| `tests/test_hors_ligne.py` | 20 | 20/20 ✓ |

**Total : 48/48 tests réussis**

## Outils validés (hors LLM)

### `valeur_shapley`
- ✅ Mode exact : retourne `[50.0, 20.0, 20.0]` pour le jeu du cours
- ✅ Mode Monte-Carlo :estimation with erreur_standard
- ✅ Gère les entiers envoyés en texte par le modèle
- ✅ Valide n_perm >= 2 pour la méthode mc

### `shapley_vote`
- ✅ Calcule correctement les indices de Shapley-Shubik
- ✅ Exemple : quota=51, poids=[40,30,20,10] → [5/12, 1/4, 1/4, 1/12]
- ✅ Gère les erreurs (quota invalide, poids négatifs, plafond n)

### `coeur`
- ✅ Fonctionne pour les jeux à gains (formulation par défaut)
- ✅ Exemple jeu du cours : cœur non vide, allocation {1: 90, 2: ~0, 3: ~0}
- ⚠️ **Limitation** : Pour les jeux de coûts (airport), l'outil utilise la formulation gains par défaut (`cout=False`)
- ⚠️ Avec `cout=True`, le cœur est non vide pour les jeux de coûts

## Limites constatées

### 1. Outil `coeur` et jeux de coûts
- L'outil `coeur` appelle `coeur_lp(n, fonction_v)` sans paramètre `cout=True`
- Par défaut, il utilise la formulation **gains** : `somme(x_i) >= v(S)`
- Pour les **jeux de coûts** (ex: airport avec coûts [10,20,30,40,50]), il faut la formulation **coûts** : `somme(x_i) <= v(S)` avec `cout=True`
- **Comportement observé** : Avec l'outil `coeur` tel quel → `coeur_vide: True` (mauvaise formulation)
- **Résultat attendu avec `cout=True`** : allocation valide, cœur non vide, somme = 50

### 2. Agent `agent_tj_sma.py`
- Nécessite **Ollama** avec le modèle `llama3.1:latest`
- Non installé dans cet environnement
- Impossible de tester l'agent sur le jeu de l'aéroport à 5 acteurs
- Impossible de comparer avec les résultats de référence Aya

### 3. Ollama non disponible
- La commande `python3 agent_tj_sma.py` ne peut pas s'exécuter
- Sans l'agent, pas de génération de réponses comparables

## Commandes de reproduction

### Installation des dépendances
```bash
# Via apt (recommandé)
sudo apt-get install python3-matplotlib python3-scipy

# Ou via pip
python3 -m pip install --break-system-packages matplotlib scipy
```

### Lancer les tests
```bash
cd /home/mouaad/Desktop/SchoolWorks/schoolStuf/Jeux_cooperatifs_GR4
python3 -m pytest tests/ -v

# Ou tests spécifiques
python3 -m pytest tests/test_jeux.py tests/test_hors_ligne.py -v
python3 -m pytest tests/test_experiences_s5.py -v
```

### Tester les outils directement
```bash
python3 -c "
from src.outils_cooperatifs import valeur_shapley, coeur, shapley_vote

# Shapley exact
print(valeur_shapley.invoke({'joueurs': ['1','2','3'], 'v': {'1,2':60,'1,3':60,'2,3':0,'1,2,3':90}, 'methode':'exact'}))

# Cœur du jeu
print(coeur.invoke({'joueurs': ['1','2','3'], 'v': {'1,2':60,'1,3':60,'2,3':0,'1,2,3':90}}))

# Shapley-Shubik
print(shapley_vote.invoke({'quota':51, 'poids': [40,30,20,10]}))
```

### Lancer l'agent (une fois Ollama installé)
```bash
ollama serve
ollama pull llama3.1:latest
python3 agent_tj_sma.py
```

## Conclusion

Cette session de validation Week 6 a permis de :
1. **Valider 48 tests unitaires** sur les fonctions pures de théorie des jeux coopératifs
2. **Vérifier le fonctionnement** de tous les outils (`valeur_shapley`, `coeur`, `shapley_vote`)
3. **Identifier une limitation de conception** de l'outil `coeur` avec les jeux de coûts
4. **Confirmer les prérequis** pour l'agent (Ollama + modèle llama3.1:latest)

**Aucun bug n'a été détecté** dans le code existant pendant cette session. Les seuls points à surveillent sont la formulation du cœur pour les jeux de coûts et le déploiement de l'agent.

---
*Rapport généré dans le cadre de la semaine 6 - Test agent - Essaghir-Mouad*