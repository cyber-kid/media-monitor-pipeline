def classify_sentiment(api_key: str, text: str) -> str:
    """Return one of: positive | neutral | negative.
    Wire your LLM provider here. Fixed prompt: classify the sentiment of the
    given Ukrainian/Russian text toward the brand; answer with exactly one word."""
    raise NotImplementedError("Wire an LLM provider to use the 'llm' backend; default is 'local'.")
