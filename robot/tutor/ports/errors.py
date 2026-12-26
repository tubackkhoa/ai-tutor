class ProviderUnavailableError(RuntimeError):
    """Raised when a replaceable provider cannot serve a request."""


class ToolUnavailableError(RuntimeError):
    """Raised when a tool server cannot run a tool call."""
