import mock_llm
from services.llm_client import call_llm

mock_llm.reset()

response = call_llm(
    [
        {
            "role": "user",
            "content": "Tell me about Tata Play"
        }
    ],
    max_tokens=3
)

print(response)