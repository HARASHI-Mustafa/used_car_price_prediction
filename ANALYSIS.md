# Rapport d'Analyse du Projet : Prédiction des Prix de Voitures d'Occasion

## 1. Vue d'Ensemble
Ce projet est un pipeline complet d'apprentissage automatique (Machine Learning) conçu pour prédire les prix des voitures d'occasion au Maroc en utilisant des données extraites d'Avito.ma. Il couvre toutes les étapes, du scraping des données au déploiement d'un modèle de prédiction.

## 2. Architecture Technique
Le projet est structuré de manière modulaire :
- **`scraper.py`** : Collecte des données via web scraping (BeautifulSoup).
- **`data_cleaning.py`** : Nettoyage, gestion des valeurs manquantes et analyse statistique.
- **`price_prediction.py`** : Ingénierie des caractéristiques et entraînement du modèle CatBoost.
- **`test_model.py`** : Script de validation et exemples de prédictions.
- **`app.py`** : Interface en ligne de commande (CLI) pour orchestrer le pipeline.
- **`config.py`** : Paramètres globaux et gestion de la base de données SQLite.

## 3. Analyse des Données (Base de données `used_cars.db`)
La base de données contient actuellement **8 448 enregistrements**.
- **Distribution des Marques** : Les marques les plus représentées sont Volkswagen (952), Mercedes-Benz (833) et Renault (740).
- **Qualité des Données** :
    - 5 541 enregistrements possèdent un prix (données d'entraînement).
    - 2 907 enregistrements ont des prix manquants (données de prédiction).
- **Prétraitement** : Le nettoyage gère intelligemment les valeurs manquantes en utilisant la médiane ou le mode par marque, ce qui préserve la distribution spécifique à chaque constructeur.

## 4. Performance du Modèle
Le modèle utilise l'algorithme **CatBoost Regressor**, particulièrement efficace pour les données catégorielles.
- **Indicateurs Clés** (selon le README et les tests) :
    - **R² Score** : 0.836 (Le modèle explique 83.6% de la variance des prix).
    - **MAE** : ~24 311 MAD (Erreur moyenne absolue).
    - **Précision** : ~85.6%.
- **Exemples de Prédictions** (Vérifiés via `test_model.py`) :
    - RENAULT Clio (2020) : ~143 000 MAD
    - MERCEDES-BENZ Classe C (2021) : ~410 000 MAD
    - DACIA Sandero (2022) : ~100 000 MAD

## 5. Forces du Projet
- **Normalisation des Marques** : Utilisation de `difflib` pour corriger les erreurs de saisie des marques lors du scraping.
- **Ingénierie des Caractéristiques** : Création de variables pertinentes comme `is_premium`, `car_age`, et `mileage_per_year`.
- **Pipeline de Nettoyage Robuste** : Stratégie de remplissage des valeurs manquantes par marque.

## 6. Recommandations Techniques
1. **Amélioration de la Modularité** : Découpler davantage la logique de base de données dans un module dédié (DAO pattern).
2. **Gestion des Erreurs** : Renforcer la gestion des exceptions dans le scraper pour mieux gérer les timeouts et les changements de structure HTML.
3. **Optimisation du Modèle** : Expérimenter avec l'optimisation des hyperparamètres (GridSearch/Optuna) pour améliorer le score R².
4. **Validation Croisée** : Utiliser systématiquement la validation croisée (K-Fold) pour une estimation plus robuste de la performance.
5. **Monitoring** : Ajouter des logs plus détaillés pour suivre l'exécution du pipeline sur de grands volumes de données.

---
*Rapport généré automatiquement par Jules.*
