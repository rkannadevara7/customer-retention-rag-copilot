from services.llm_client import call_llm

response = call_llm(
    [
        {
            "role": "user",
            "content": "Hello"
        }
    ]
)

print(response)