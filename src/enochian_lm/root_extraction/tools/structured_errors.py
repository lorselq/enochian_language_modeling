from __future__ import annotations


class StructuredOutputExhausted(RuntimeError):
    """Raised after a provider exhausts strict structured-output repairs."""

    def __init__(
        self,
        *,
        source: str,
        model: str,
        attempts: int,
        last_response: str = "",
        cause: Exception | None = None,
    ) -> None:
        self.source = source
        self.model = model
        self.attempts = attempts
        self.last_response = last_response
        self.cause = cause
        super().__init__(
            f"{source} model {model!r} failed strict structured-output "
            f"validation after {attempts} attempts"
        )
