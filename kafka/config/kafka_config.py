
import os


# Kafka broker accessible depuis Mac
KAFKA_BOOTSTRAP_SERVERS = os.getenv(
    "KAFKA_BOOTSTRAP_SERVERS",
    "localhost:29092"
)

# Topics
CREDIT_EVENTS_TOPIC = "credit-events"
CREDIT_PREDICTIONS_TOPIC = "credit-predictions"
CREDIT_DLQ_TOPIC = "credit-dlq"

# Producer configuration
PRODUCER_CONFIG = {
    "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS,

    # Fiabilité de livraison
    "acks": "all", 
    "enable.idempotence": True, #9alal mn production dyal les resultat f deuxieme essaie wla 3eme ... 

    # Retry automatique
    "retries": 10, 
    "retry.backoff.ms": 500,

    # Performance
    "compression.type": "snappy", #compresser les messages 
    "batch.size": 32768,
    "linger.ms": 10, #tsana bach itjam3o les messages 

    # Sécurité et stabilité
    "max.in.flight.requests.per.connection": 5,
    "request.timeout.ms": 30000,
    "delivery.timeout.ms": 120000,
}

# Nombre de tentatives applicatives
MAX_APPLICATION_RETRIES = 3
