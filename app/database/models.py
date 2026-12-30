from datetime import datetime

from sqlalchemy import (
    BigInteger,
    String,
    Float,
    Integer,
    DateTime,
    JSON,
    UniqueConstraint,
    Index
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"

    customer_id: Mapped[str] = mapped_column(
        String(100), primary_key=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow
    )


class CreditEvent(Base):
    __tablename__ = "credit_events"

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=True
    )
    event_id: Mapped[str] = mapped_column(
        String(100), nullable=False, unique=True
    )
    customer_id: Mapped[str] = mapped_column(
        String(100), nullable=False, index=True
    )
    event_type: Mapped[str | None] = mapped_column(String(100))
    event_timestamp: Mapped[datetime | None] = mapped_column(DateTime)
    raw_event: Mapped[dict | None] = mapped_column(JSON)
    received_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=True
    )
    model_name: Mapped[str] = mapped_column(String(150), nullable=False)
    model_version: Mapped[str] = mapped_column(String(50), nullable=False)
    model_uri: Mapped[str] = mapped_column(String(500))
    registered_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow
    )

    __table_args__ = (
        UniqueConstraint(
            "model_name",
            "model_version",
            name="uq_model_name_version"
        ),
    )


class CreditPrediction(Base):
    __tablename__ = "credit_predictions"

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=True
    )
    prediction_id: Mapped[str] = mapped_column(
        String(200), nullable=False
    )
    event_id: Mapped[str] = mapped_column(
        String(100), nullable=False
    )
    customer_id: Mapped[str] = mapped_column(
        String(100), nullable=False, index=True
    )
    default_probability: Mapped[float] = mapped_column(
        Float, nullable=False
    )
    risk_level: Mapped[str] = mapped_column(
        String(20), nullable=False
    )
    model_name: Mapped[str] = mapped_column(
        String(150), nullable=False
    )
    model_version: Mapped[str] = mapped_column(
        String(50), nullable=False
    )
    model_uri: Mapped[str] = mapped_column(String(500))
    prediction_timestamp: Mapped[datetime] = mapped_column(
        DateTime, nullable=False
    )
    batch_id: Mapped[int] = mapped_column(Integer, nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "event_id",
            "model_version",
            name="uq_event_model_prediction"
        ),
        Index("ix_prediction_risk_level", "risk_level"),
        Index("ix_prediction_timestamp", "prediction_timestamp"),
    )


class SystemMetric(Base):
    __tablename__ = "system_metrics"

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=True
    )
    batch_id: Mapped[int] = mapped_column(Integer, nullable=False)
    metric_name: Mapped[str] = mapped_column(String(100), nullable=False)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow
    )

    __table_args__ = (
        UniqueConstraint(
            "batch_id",
            "metric_name",
            name="uq_batch_metric"
        ),
    )
