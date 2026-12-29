from pyspark.sql import functions as F


def prepare_model_features(valid_events, feature_names):

    # Keep only the columns required by the model
    features_df = valid_events.select(
        "event_id",
        "customer_id",
        "event_timestamp",
        *feature_names
    )

    return features_df