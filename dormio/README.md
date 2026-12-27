# Dormio : analyse de données e-commerce

Projet d'entraînement sur une boutique de literie en ligne fictive.
Objectif : aider une direction marketing à décider où investir son budget d'acquisition, quels clients relancer et quelles offres garder.

**Compétences travaillées :** SQL (DuckDB), cohortes, segmentation RFM et k-means, CAC/ROAS, A/B testing.

> Les données et les énoncés ont été générés avec une IA. Les analyses et les solutions sont les miennes.

## Données

| Fichier | Contenu | Lignes |
|---|---|---|
| `orders.csv` | Commandes, de janvier 2025 à novembre 2026 | 10 169 |
| `customers.csv` | Clients et canal d'acquisition | 6 000 |
| `marketing_spend.csv` | Dépenses mensuelles par canal | 92 |
| `ab_test.csv` | Visiteurs d'un A/B test simulé | 52 000 |

## Installation (Windows, Python 3.12)

```
git clone https://github.com/JMzhou-data/Portfolio.git
cd Portfolio\dormio
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
jupyter lab
```

## Avancement

| Module | Question traitée | État |
|---|---|---|
| 1. SQL analytique | Quels canaux et quels mois rapportent vraiment, une fois les retours déduits ? | À faire |
| 2. Cohortes | Les clients du Black Friday rachètent-ils autant que les autres ? | À faire |
| 3. RFM et clustering | Quels clients relancer en priorité, et avec quelle offre ? | À faire |
| 4. CAC et ROAS | Faut-il réduire le budget Paid Social ? | À faire |
| 5. A/B test | Mettre en avant les 100 nuits d'essai augmente-t-il les ventes ? | À faire |
| 6. Étude de cas | Faut-il répéter le Black Friday ou investir dans la fidélisation ? | À faire |