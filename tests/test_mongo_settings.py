from unittest.mock import MagicMock

from pymongo.errors import OperationFailure, ServerSelectionTimeoutError

from networksecurity import mongodb


def test_client(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(mongodb, "MongoClient", mock)
    monkeypatch.setenv("MONGO_DB_URL", "mongodb+srv://example.invalid")
    mongodb.mongo_client()
    assert mock.call_args.kwargs["tls"] is True
    assert mock.call_args.kwargs["tlsCAFile"]


def test_diagnostics():
    error = ServerSelectionTimeoutError("TLS handshake TLSV1_ALERT_INTERNAL_ERROR secret")
    message = mongodb.diagnostic(error)
    assert "ALERT_INTERNAL_ERROR" in message
    assert "secret" not in message
    assert "Authentication" in mongodb.diagnostic(OperationFailure("secret", 18))
