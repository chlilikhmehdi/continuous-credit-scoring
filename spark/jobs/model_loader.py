#had modele kaydir load l mlflow 
import mlflow
import mlflow.sklearn

from mlflow.models import get_model_info


def load_model(config):

    # Configure MLflow connection
    mlflow.set_tracking_uri(config["mlflow_uri"])

    # Select an explicit registered model version
    model_uri = (
        f"models:/{config['model_name']}/"
        f"{config['model_version']}"
    )

    # Read model metadata and input signature
    model_info = get_model_info(model_uri)

    if model_info.signature is None:
        raise ValueError(
            "The registered model has no input signature."
        )

    if model_info.signature.inputs is None:
        raise ValueError(
            "The model input signature is empty."
        )

    feature_names = (
        model_info.signature.inputs.input_names()
    )

    if not feature_names:
        raise ValueError(
            "No model input features were found."
        )

    # Load the sklearn model
    model = mlflow.sklearn.load_model(model_uri)

    # We need probabilities, not only class predictions
    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The model does not support predict_proba()."
        )

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            f"Positive class 1 not found. Classes: {classes}"
        )

    positive_class_index = classes.index(1)

    print("=" * 60)
    print("MLFLOW MODEL LOADED")
    print("=" * 60)

    print(f"Model URI: {model_uri}")
    print(f"Model features: {feature_names}")
    print(f"Model classes: {classes}")

    return (
        model,
        feature_names,
        positive_class_index,
        model_uri,
        model_info.signature
    )