from typing import Any, Dict

from fastapi import FastAPI
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware

from src import __version__
from src.model_paths import TOKENIZER_PATH, resolve_model_path
from src.model_loader import ModelLoader
from src.text_preprocessing import TextPreprocessor


class Tweet(BaseModel):
    """
    Pydantic model to validate the input for tweet sentiment prediction.

    Attributes:
        text (str): The text of the tweet to be analyzed.
    """

    text: str = Field(..., max_length=280)


# Paths to the model and tokenizer files
tokenizer_file = TOKENIZER_PATH

# Create instances of necessary classes
model_file = resolve_model_path()
preprocessor = TextPreprocessor()
model_loader = ModelLoader(model_file, tokenizer_file)

# Create the FastAPI app
app = FastAPI(
    title="Tweet Sentiment API",
    description="Predicts the sentiment (Positive/Negative) of a tweet.",
    version=__version__,
)

# Add CORS middleware to allow all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    # Must stay False: browsers reject credentialed requests when the
    # allowed origin is the "*" wildcard (CORS specification).
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def read_root() -> Dict[str, str]:
    """
    Root endpoint returning a welcome message.

    Returns:
        dict: A dictionary containing a welcome message.
    """
    return {"Hello": "World.....!!!!"}


@app.get("/health")
def health() -> Dict[str, Any]:
    """
    Health endpoint reporting whether the model is actually loaded.

    Useful as a container HEALTHCHECK: the API only accepts connections once
    the model has been loaded, which takes about a minute on a cold start.

    Returns:
        dict: Service status, resolved model path and tokenizer path.
    """
    return {
        "status": "ok",
        "version": __version__,
        "model_loaded": model_loader.model is not None,
        "model_path": model_file,
        "tokenizer_path": tokenizer_file,
    }


@app.post("/predict")
async def prediction(input_parameters: Tweet) -> Dict[str, Any]:
    """
    Endpoint for predicting the sentiment of a given tweet text.

    Args:
        input_parameters (Tweet): The input parameters containing
        the tweet text.

    Returns:
        dict: A dictionary containing the predicted sentiment
        and score.
    """
    sentiment_result = model_loader.predict_sentiment(
        input_parameters.text, preprocessor
    )
    return {"sentiment": sentiment_result["sentiment"]}
