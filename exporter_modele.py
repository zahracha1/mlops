
# ===== 1. Importer les bibliothèques =====

import mlflow  # Module principal de MLflow
import mlflow.sklearn  # Fonctions dédiées à Scikit-learn


# ===== 2. Se connecter à la base du Registry (celle du TP4) =====

mlflow.set_tracking_uri("sqlite:///mlflow.db")


# ===== 3. Charger le champion depuis le Registry =====

model = mlflow.sklearn.load_model("models:/churn-model@champion")


# ===== 4. L'enregistrer dans un dossier ordinaire : "model" =====

# serialization_format="cloudpickle" :
# Utiliser le même format qu'aux TP3 et TP4.
# Le format par défaut de MLflow 3 est refusé au chargement.

# Ce dossier sera copié dans l'image Docker.
# L'image n'aura donc plus besoin d'accéder au Registry.

mlflow.sklearn.save_model(
    model,
    "model_export",
    serialization_format="cloudpickle"
)


# ===== 5. Confirmer l'exportation =====

print("Champion exporté dans le dossier model/")
