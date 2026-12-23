import os
from typing import Iterable

# The Keras model is not versioned: it is looked up in the repository folder
# first, then in the folder mounted as a Docker volume.
MODEL_SEARCH_PATHS = (
    "model_files/model.keras",
    "_local_model_files/model.keras",
)

TOKENIZER_PATH = "model_files/tokenizer.pickle"


def resolve_model_path(search_paths: Iterable[str] = MODEL_SEARCH_PATHS) -> str:
    """
    Return the first existing model path among the candidates.

    Args:
        search_paths (Iterable[str]): Candidate paths, in priority order.

    Returns:
        str: The first path that points to an existing file.

    Raises:
        FileNotFoundError: If no candidate exists, with an actionable message
        listing the paths that were searched. Without this check, TensorFlow
        fails later with an opaque ``OSError``.
    """
    search_paths = list(search_paths)

    for candidate in search_paths:
        if os.path.isfile(candidate):
            return candidate

    searched = "\n".join(f"  - {os.path.abspath(p)}" for p in search_paths)
    raise FileNotFoundError(
        "The Keras model 'model.keras' was not found. Searched in:\n"
        f"{searched}\n"
        "The model is not versioned in this repository. Either place it in "
        "'model_files/', or mount the folder that contains it on "
        "'/app/_local_model_files' when running the container "
        "(see README, sections 5 and 8)."
    )
