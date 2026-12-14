
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np
import yaml
import logging
import os
import pickle
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config():
    with open("configs/config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train(config: dict):
    """Entrainement d'un modele de recommandation basique."""

    # Charger les donnees
    df = pd.read_csv(config["data"]["processed_path"])

    # Extraction de la seed pour la reproductibilite
    seed = config.get("model", {}).get(
        "seed",
        config.get("data", {}).get("random_seed", 42)
    )

    # Split train/test
    train_df, test_df = train_test_split(
        df,
        test_size=config["data"]["test_size"],
        random_state=seed
    )

    test_df = test_df.copy()

    logger.info(f"Train : {len(train_df)} ratings")
    logger.info(f"Test : {len(test_df)} ratings")

    # Creer une matrice user-item
    train_matrix = train_df.pivot_table(
        index="user_id",
        columns="movie_id",
        values="rating_normalized",
        fill_value=0
    )

    logger.info(f"Matrice user-item : {train_matrix.shape}")

    # Modele baseline : moyenne par film
    movie_means = train_df.groupby(
        "movie_id"
    )["rating_normalized"].mean()

    # Generer les predictions
    test_df["predicted"] = test_df["movie_id"].map(
        movie_means
    ).fillna(0.5)

    # Calculer la RMSE
    rmse = np.sqrt(
        mean_squared_error(
            test_df["rating_normalized"],
            test_df["predicted"]
        )
    )

    logger.info(f"RMSE : {rmse:.4f}")

    # Sauvegarder le modele
    os.makedirs("models", exist_ok=True)

    with open("models/recommender.pkl", "wb") as f:
        pickle.dump(movie_means, f)

    # Sauvegarder les metriques
    metrics = {"rmse": float(rmse)}

    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Modele et metriques sauvegardes.")

    return rmse, movie_means


# Enregistrement de l'experience avec MLflow
if __name__ == "__main__":

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment("recommender-baseline")

    with mlflow.start_run(run_name="baseline-mean"):

        config = load_config()

        # Logger les parametres
        if "model" in config:
            mlflow.log_params(config["model"])

        mlflow.log_param("algorithm", "baseline_mean")
        mlflow.log_param(
            "test_size",
            config["data"]["test_size"]
        )

        # Entrainer le modele
        rmse, model = train(config)

        # Logger les metriques
        mlflow.log_metric("rmse", rmse)

        # Logger les artefacts
        mlflow.log_artifact("models/recommender.pkl")
        mlflow.log_artifact("models/metrics.json")

        logger.info("Run MLflow enregistre !")
