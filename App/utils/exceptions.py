"""
Custom exceptions for SmartCare-AI
"""
import uuid
from typing import Any, Dict, Tuple


class SmartCareException(Exception):
    """Base exception for SmartCare-AI"""
    
    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class ValidationError(SmartCareException):
    """Validation error"""
    
    def __init__(self, message: str):
        super().__init__(message, status_code=400)


class VectorStoreError(SmartCareException):
    """Vector store operation error"""
    
    def __init__(self, message: str):
        super().__init__(message, status_code=500)


class ConfigurationError(SmartCareException):
    """Configuration error"""
    
    def __init__(self, message: str):
        super().__init__(message, status_code=500)


class ModelUnavailableError(SmartCareException):
    """Raised when a required ML model (e.g. the DDI checkpoint) isn't loaded"""

    def __init__(self, message: str):
        super().__init__(message, status_code=503)


def internal_error_response(logger, context: str, error: Exception) -> Tuple[Dict[str, Any], int]:
    """
    Build a safe 500 response for an unexpected exception.

    The full exception (message, stack trace) is logged server-side with a
    correlation id, but NEVER sent to the client — raw exception text can
    leak internals (file paths, SQL, connection strings, library versions)
    that are useful to an attacker and unprofessional to expose in an API
    response. The client gets the correlation id so it can be matched back
    to server logs when reporting an issue.

    Usage:
        except Exception as e:
            body, status = internal_error_response(logger, "semantic search", e)
            return jsonify(body), status
    """
    error_id = uuid.uuid4().hex[:12]
    logger.error("Unexpected error in %s [error_id=%s]: %s", context, error_id, error, exc_info=True)
    return (
        {
            "error": "Internal Server Error",
            "message": "An unexpected error occurred. Please try again or contact support.",
            "error_id": error_id,
        },
        500,
    )
