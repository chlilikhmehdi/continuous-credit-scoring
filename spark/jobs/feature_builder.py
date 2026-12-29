
def prepare_model_features(valid_events, feature_names):
    """
    Prepare model input while avoiding duplicate columns.
    Keep event metadata for prediction output.
    """

    metadata_columns = [
        "event_id",
        "customer_id",
        "event_timestamp"
    ]

    # Remove duplicate feature names while preserving order
    unique_features = list(dict.fromkeys(feature_names))

    # Avoid selecting metadata columns twice
    selected_features = [
        feature
        for feature in unique_features
        if feature not in metadata_columns
    ]

    columns = metadata_columns + selected_features

    return valid_events.select(*columns)
