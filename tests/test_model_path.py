import os
import pytest

from src.model_paths import resolve_model_path


def test_resolve_model_path_returns_first_existing(tmp_path) -> None:
    """
    The first existing candidate must be returned, in declaration order.
    """
    missing = str(tmp_path / "absent.keras")
    present = tmp_path / "present.keras"
    present.write_bytes(b"not a real model")

    result = resolve_model_path([missing, str(present)])
    assert result == str(present)


def test_resolve_model_path_raises_actionable_error(tmp_path) -> None:
    """
    When no candidate exists, the error must name every searched path so the
    cause is obvious (a missing Docker volume, typically).
    """
    candidates = [
        str(tmp_path / "model_files" / "model.keras"),
        str(tmp_path / "_local_model_files" / "model.keras"),
    ]

    with pytest.raises(FileNotFoundError) as excinfo:
        resolve_model_path(candidates)

    message = str(excinfo.value)
    for candidate in candidates:
        assert os.path.abspath(candidate) in message
    assert "_local_model_files" in message
