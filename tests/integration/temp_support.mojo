"""Temporary directory cleanup that never hides a test failure."""

from std.tempfile import TemporaryDirectory


struct TestDirectory:
    """Propagate errors from the test body even when cleanup succeeds."""

    var _directory: TemporaryDirectory

    def __init__(out self) raises:
        self._directory = TemporaryDirectory()

    def __enter__(self) -> String:
        return self._directory.__enter__()

    def __exit__(self) raises:
        self._directory.__exit__()

    def __exit__(self, error: Error) -> Bool:
        # The standard manager returns True on successful cleanup, which
        # also tells the with statement to suppress the original error.
        _ = self._directory.__exit__(error)
        return False
