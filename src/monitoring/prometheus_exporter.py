
from prometheus_client import start_http_server

from src.monitoring.metrics import update_system_metrics


_server_started = False


def start_metrics_server(port: int = 8000):
    """
    Start the Prometheus HTTP metrics exporter.
    """

    global _server_started

    if _server_started:
        return

    start_http_server(port)

    _server_started = True

    print(
        f"Prometheus metrics exporter started on port {port}"
    )


def collect_system_metrics():
    """
    Collect CPU, RAM and disk usage.
    """

    import psutil

    cpu = psutil.cpu_percent(interval=0.2)
    memory = psutil.virtual_memory().percent
    disk = psutil.disk_usage("/").percent

    update_system_metrics(
        cpu_percent=cpu,
        memory_percent=memory,
        disk_percent=disk,
    )

    return {
        "cpu_percent": cpu,
        "memory_percent": memory,
        "disk_percent": disk,
    }
