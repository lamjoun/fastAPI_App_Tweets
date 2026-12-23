from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)


def test_read_root() -> None:
    """
    Test the root endpoint.

    Ensures that the root endpoint returns a status code of 200 and the correct
    JSON response.

    Raises:
        AssertionError: If the response does not match the expected values.
    """
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"Hello": "World.....!!!!"}


def test_health() -> None:
    """
    Test the health endpoint.

    Ensures the service reports a loaded model and the paths it resolved.

    Raises:
        AssertionError: If the response does not match the expected values.
    """
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["model_path"].endswith("model.keras")


def test_prediction_rejects_too_long_text() -> None:
    """
    Test that a text longer than 280 characters is rejected.

    Raises:
        AssertionError: If the API does not answer 422.
    """
    response = client.post("/predict", json={"text": "a" * 281})
    assert response.status_code == 422


def test_prediction() -> None:
    """
    Test the prediction endpoint.

    Ensures that the prediction endpoint returns a status code of 200 and
    contains a "sentiment" key in the JSON response.

    Raises:
        AssertionError: If the response does not match the expected values.
    """
    response = client.post("/predict", json={"text": "This is a test tweet!"})
    assert response.status_code == 200
    assert "sentiment" in response.json()
