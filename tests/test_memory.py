import mock_llm
from services.llm_client import call_llm

# ---------------------------------
# Test 1
# ---------------------------------

mock_llm.reset()
response = call_llm(
    [
        {
            "role": "user",
            "content": "What is my name?"
        }
    ]
)

print("Without Context:")
print(response)

# ---------------------------------
# Test 2
# ---------------------------------

mock_llm.reset()

response = call_llm(
    [
        {
            "role": "user",
            "content": "My name is Asha."
        },
        {
            "role": "assistant",
            "content": "Nice to meet you."
        },
        {
            "role": "user",
            "content": "What is my name?"
        }
    ]
)

print("\nWith Context:")
print(response)