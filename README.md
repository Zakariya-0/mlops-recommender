
# TP1 - MLOps : MovieLens Recommender

## Auteur

- Nom : Zakariya Sahid
- Module : MLOps

## Description

Ce projet consiste a mettre en place un premier pipeline
Machine Learning pour un systeme de recommandation de films
en utilisant le dataset MovieLens 1M.

## Objectifs

- Structurer un projet MLOps.
- Configurer un environnement virtuel Python.
- Charger et nettoyer les donnees MovieLens.
- Entrainer un modele de recommandation baseline.
- Evaluer le modele avec la RMSE.
- Suivre les experiences avec MLflow.
- Versionner le code avec Git et GitHub.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- MLflow
- DVC
- PyYAML
- Git et GitHub

## Structure du projet

    src/
        data/
        features/
        models/
        serving/
        monitoring/
    data/
        raw/
        processed/
        features/
    models/
    tests/
    configs/
    notebooks/
    .github/workflows/

## Installation sous Windows CMD

    python -m venv venv

    venv\Scripts\activate.bat

    pip install -r requirements.txt

## Telechargement des donnees

Dataset officiel :
https://grouplens.org/datasets/movielens/1m/

    curl.exe -L "https://files.grouplens.org/datasets/movielens/ml-1m.zip" -o "data\raw\ml-1m.zip"

    python -m zipfile -e "data\raw\ml-1m.zip" "data\raw"

## Execution du pipeline

### Preprocessing

    python src/data/load_data.py

### Entrainement

    python src/models/train.py

### Interface MLflow

    mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

Interface disponible sur :
http://127.0.0.1:5000

## Modele

Le modele baseline utilise la moyenne des notes de chaque
film pour predire les evaluations des utilisateurs.

Les donnees sont divisees en 80 % pour l'entrainement
et 20 % pour le test.

## Evaluation

La metrique utilisee est la RMSE (Root Mean Squared Error).

Les resultats sont sauvegardes dans models/metrics.json
et enregistres dans MLflow.


## Resultats experimentaux

Le modele baseline a ete entraine avec succes sur MovieLens 1M.

- Algorithme : Baseline Mean
- Seed : 42
- Donnees d'entrainement : 80 %
- Donnees de test : 20 %
- RMSE normalisee : 0.19646584856522495
- Statut : Finished

### Interface MLflow

#### Parametres et resultats

![MLflow Overview](screenshots/mlflow-overview.webp)

#### Visualisation de la RMSE

![MLflow Metrics](screenshots/mlflow-metrics.webp)

#### Artefacts generes

![MLflow Artifacts](screenshots/mlflow-artifacts.webp)


## Conclusion

Ce TP permet de mettre en place les bases d'un projet
MLOps reproductible, structure et versionne.
