from spark.jobs.config import get_config

from spark.jobs.model_loader import load_model


def main():

    config = get_config()

    (
        model,
        feature_names,
        positive_class_index,
        model_uri,
        signature
    ) = load_model(config)

    print("\n" + "=" * 60)
    print("MODEL INPUT FEATURES")
    print("=" * 60)

    for column in signature.inputs:

        print(
            f"Feature: {column.name} "
            f"| Type: {column.type}"
        )

    print("\nModel URI:", model_uri)

    print(
        "Positive class index:",
        positive_class_index
    )


if __name__ == "__main__":
    main()