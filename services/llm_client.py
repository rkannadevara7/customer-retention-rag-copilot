"""
LLM client wrapper.

Supports:
- Mock endpoint (grading mode)
- Live endpoint (environment switch)
- Retry logic for HTTP 429
- Standardized error handling
"""

import os
import time

import requests
import mock_llm


BASE_DELAY = 0.05
DEFAULT_MODEL = "openai/gpt-4o-mini"


def get_endpoint():
    """
    Return endpoint URL based on mode.

    Uses:
    - mock_llm.URL when LLM_MODE is not live
    - real URL from environment when LLM_MODE=live
    """
    if os.getenv("LLM_MODE") == "live":
        return os.getenv("LLM_URL")

    return mock_llm.URL


def call_llm(
    messages,
    temperature=0.0,
    max_tokens=300,
):
    """
    Send messages to the LLM API.

    Parameters
    ----------
    messages : list
        OpenAI-style message list.

    temperature : float
        Sampling temperature.

    max_tokens : int
        Maximum generation length.

    Returns
    -------
    str
        Model response text.

    Raises
    ------
    RuntimeError
        For API failures.
    """

    headers = {
        "Authorization": f"Bearer {os.getenv('API_KEY', 'dummy-key')}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if os.getenv("LLM_MODE") == "live":
        post_function = requests.post
    else:
        post_function = mock_llm.post

    endpoint = get_endpoint()

    for retry_number in range(4):

        response = post_function(
            endpoint,
            headers=headers,
            json=payload,
        )

        if response.status_code == 200:

            data = response.json()

            choice = data["choices"][0]

            finish_reason = choice["finish_reason"]

            if finish_reason == "length":
                print(
                    "[INFO] finish_reason=length"
                )

            return choice["message"]["content"]

        if response.status_code == 429:

            if retry_number < 3:

                delay = (
                    BASE_DELAY
                    * (2 ** retry_number)
                )

                time.sleep(delay)

                continue

            raise RuntimeError(
                "Rate limit retry exhausted."
            )

        if response.status_code == 400:
            raise RuntimeError(
                "400 Bad Request"
            )

        if response.status_code == 401:
            raise RuntimeError(
                "401 Unauthorized"
            )

        if response.status_code == 404:
            raise RuntimeError(
                "404 Not Found"
            )

        raise RuntimeError(
            f"Unexpected status code: "
            f"{response.status_code}"
        )