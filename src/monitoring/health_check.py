
import os
import socket
import urllib.request
import urllib.error


def check_tcp_service(host: str, port: int, timeout: float = 2.0):
    try:
        with socket.create_connection(
            (host, port),
            timeout=timeout,
        ):
            return True
    except OSError:
        return False


def check_http_service(url: str, timeout: float = 3.0):
    try:
        request = urllib.request.Request(
            url,
            method="GET",
        )

        with urllib.request.urlopen(
            request,
            timeout=timeout,
        ) as response:
            return 200 <= response.status < 500

    except (OSError, urllib.error.URLError):
        return False


def run_health_checks():
    """
    Check the availability of the project's main services.
    """

    kafka_host = os.getenv(
        "KAFKA_HEALTH_HOST",
        "127.0.0.1",
    )

    kafka_port = int(
        os.getenv("KAFKA_HEALTH_PORT", "29092")
    )

    mysql_host = os.getenv(
        "MYSQL_HOST",
        "127.0.0.1",
    )

    mysql_port = int(
        os.getenv("MYSQL_PORT", "3307")
    )

    mlflow_url = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5001",
    ).rstrip("/")

    results = {
        "kafka": check_tcp_service(
            kafka_host,
            kafka_port,
        ),

        "mysql": check_tcp_service(
            mysql_host,
            mysql_port,
        ),

        "mlflow": check_http_service(
            f"{mlflow_url}/",
        ),
    }

    results["overall"] = all(results.values())

    return results


def main():
    results = run_health_checks()

    print("\n========== SERVICE HEALTH CHECK ==========\n")

    for service, available in results.items():
        if service == "overall":
            continue

        status = "UP" if available else "DOWN"

        print(f"{service.upper():10} : {status}")

    print("\n------------------------------------------")

    print(
        "OVERALL STATUS:",
        "HEALTHY" if results["overall"] else "DEGRADED",
    )

    if not results["overall"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

