
from app.database.connection import check_connection, create_tables
from app.database.analytics import (
    get_predictions_by_risk,
    get_database_summary,
)

def main():
    print("\n========== MYSQL DATABASE CHECK ==========\n")

    check_connection()
    create_tables()

    print("MySQL connection: OK")

    print("\nDatabase summary:")

    summary = get_database_summary()

    for table, count in summary.items():
        print(f"{table}: {count}")

    print("\nPredictions by risk:")

    for row in get_predictions_by_risk():
        print(dict(row))

    print("\nDatabase check completed.")


if __name__ == "__main__":
    main()
