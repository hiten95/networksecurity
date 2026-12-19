import re

_URI = re.compile(r"mongodb(?:\+srv)?://\S+", re.IGNORECASE)


def redact(message: str) -> str:
    return _URI.sub("[MongoDB URI redacted]", message)


class NetworkSecurityException(Exception):
    """Preserve the original failure location across pipeline stages."""

    def __init__(self, error_message: Exception | str, error_details=None):
        if isinstance(error_message, NetworkSecurityException):
            self.filename = error_message.filename
            self.lineno = error_message.lineno
            self.error_message = error_message.error_message
        else:
            tb = getattr(error_message, "__traceback__", None)
            while tb and tb.tb_next:
                tb = tb.tb_next
            self.filename = tb.tb_frame.f_code.co_filename if tb else None
            self.lineno = tb.tb_lineno if tb else None
            self.error_message = redact(str(error_message))
        location = f"{self.filename}:{self.lineno}: " if self.filename else ""
        super().__init__(location + self.error_message)
