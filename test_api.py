import sys
import json
import requests
from typing import Dict


def get_input_data(test_positive_sentiment: bool) -> Dict[str, str]:
    """
    Get the input data for the test based on the sentiment type.

    Args:
        test_positive_sentiment (bool): Flag to determine the type
        of sentiment to test.

    Returns:
        Dict[str, str]: The input data for the test.
    """
    if test_positive_sentiment:
        return {"text": "holla"}
    else:
        return {"text": "nooo danny kicked adam totally going win"}


def main() -> None:
    """
    Main function to test the sentiment prediction endpoint.

    Determines the type of sentiment to test, sends the input data
    to the prediction endpoint, and asserts the response matches
    the expected sentiment.

    Raises:
        AssertionError: If the response does not match
        the expected sentiment.
    """
    test_positive_sentiment = True

    try:
        print(sys.argv[1])
        test_positive_sentiment = False
    except IndexError:
        pass

    url = "http://localhost:8000/predict"
    input_data_test = get_input_data(test_positive_sentiment)

    response = requests.post(
        url, json=input_data_test, headers={"Content-Type": "application/json"}
    )
    print("response.text= ", response.text)

    assert (
        response.status_code == 200
    ), f"Expected status 200 but got {response.status_code}: {response.text}"

    try:
        payload = response.json()
    except json.JSONDecodeError as exc:
        raise AssertionError(f"Response is not valid JSON: {response.text}") from exc

    expected = "Positive" if test_positive_sentiment else "Negative"
    actual = payload.get("sentiment")
    assert actual == expected, f"Expected sentiment '{expected}' but got '{actual}'"


if __name__ == "__main__":
    main()
