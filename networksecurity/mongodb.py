"""Shared MongoDB settings and credential-safe diagnostics."""

import os
import re

import certifi
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import ConfigurationError, OperationFailure, ServerSelectionTimeoutError

from networksecurity.constant.training_pipeline import PROJECT_ROOT


def load_settings():
    load_dotenv(PROJECT_ROOT / ".env")


def mongo_client():
    load_settings()
    uri = os.getenv("MONGO_DB_URL", "").strip()
    if not uri:
        raise ConfigurationError("Missing MONGO_DB_URL")
    options = {"serverSelectionTimeoutMS": 10000, "connectTimeoutMS": 5000}
    if uri.startswith("mongodb+srv://"):
        options.update(tls=True, tlsCAFile=certifi.where())
    return MongoClient(uri, **options)


def diagnostic(error: Exception) -> str:
    if isinstance(error, OperationFailure):
        if error.code in (18, 8000):
            return "Authentication failed. Check the database user and password in MONGO_DB_URL."
        if error.code == 13:
            return "Access denied. Check database read permissions."
    if isinstance(error, ServerSelectionTimeoutError):
        message = str(error).upper()
        if "CERTIFICATE_VERIFY_FAILED" in message:
            return "TLS certificate verification failed. Check the system clock and CA trust."
        if "HANDSHAKE" in message or "TLS" in message:
            alert = re.search(r"ALERT_[A-Z_]+", message)
            detail = f" ({alert.group()})" if alert else ""
            return f"TLS handshake failed{detail}. Check Atlas IP access and network filtering."
        return "Server selection timed out. Check cluster availability and network access."
    if isinstance(error, ConfigurationError):
        return "Check MONGO_DB_URL in .env and DNS resolution for the cluster."
    return "MongoDB operation failed. Check connectivity and database permissions."
