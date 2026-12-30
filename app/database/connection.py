import os

from sqlalchemy import URL, create_engine
from sqlalchemy.orm import sessionmaker

from dotenv import load_dotenv

from app.database.models import Base

load_dotenv()


def build_database_url():
    return URL.create(
        drivername="mysql+pymysql",
        username=os.getenv("MYSQL_USER", "credit_user"),
        password=os.getenv("MYSQL_PASSWORD"),
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        database=os.getenv("MYSQL_DATABASE", "credit_scoring"),
        query={"charset": "utf8mb4"},
    )


engine = create_engine(
    build_database_url(),
    pool_pre_ping=True,
    pool_recycle=3600,
    pool_size=5,
    max_overflow=10,
    echo=False,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


def create_tables():
    Base.metadata.create_all(bind=engine)


def check_connection():
    with engine.connect() as connection:
        connection.exec_driver_sql("SELECT 1")
    return True
