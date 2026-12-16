# Résultats S5 : expériences de Monte-Carlo

## Expérience 1 : erreur selon K (n = 10, 20 graines)

| K | erreur moyenne | écart-type |
|---|---|---|
| 10 | 61.8427 | 17.2962 |
| 30 | 38.8358 | 11.4614 |
| 100 | 20.1728 | 5.9068 |
| 300 | 11.5932 | 3.4510 |
| 1000 | 6.0266 | 2.2382 |
| 3000 | 3.4660 | 1.0615 |
| 10000 | 2.1131 | 0.6401 |

Pente log-log mesurée : **-0.502** (théorie : -0,5, écart 0.002).

## Expérience 2 : temps de calcul (K = 1000)

| n | exact (s) | Monte-Carlo (s) |
|---|---|---|
| 5 | 0.0004 | 0.0221 |
| 8 | 0.0018 | 0.0353 |
| 11 | 0.0053 | 0.0394 |
| 14 | 0.0482 | 0.0563 |
| 17 | 0.5390 | 0.0935 |
| 20 | 5.0997 | 0.1008 |

Premier n où l'exact devient plus lent que Monte-Carlo : 17. Croisement théorique (2^n > K n) : n = 14.
