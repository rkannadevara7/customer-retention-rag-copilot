import mock_llm

from services.llm_client import call_llm

mock_llm.reset()

success_count = 0

for i in range(30):

    call_llm(
        [
            {
                "role": "user",
                "content": f"Hello {i}"
            }
        ]
    )

    success_count += 1

print(
    "Successful Calls:",
    success_count
)

print(
    "Total POST Calls:",
    mock_llm._state["calls"]
)
