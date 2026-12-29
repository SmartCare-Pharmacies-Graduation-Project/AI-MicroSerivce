"""Adapter so raw gRPC `bytes` look like the uploads the services already accept."""
import io


class BytesUpload(io.BytesIO):
    """
    A BytesIO that also quacks like a werkzeug ``FileStorage``:
    ``.filename`` / ``.name``, ``.stream`` (itself), ``.getvalue()``, ``.read()``.
    The services were written against Flask uploads; this lets the gRPC layer
    reuse them without a single change to the service code.
    """

    def __init__(self, data: bytes, filename: str = ""):
        super().__init__(data)
        self.filename = filename or None
        self.name = filename or None

    @property
    def stream(self) -> "BytesUpload":
        self.seek(0)
        return self
