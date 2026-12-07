import mock_llm

# 401 test
response = mock_llm.post(
    mock_llm.URL,
    headers={},
    json={}
)

print("401 Test:", response.status_code)

# 404 test
response = mock_llm.post(
    "https://wrong-url",
    headers={
        "Authorization": "Bearer x"
    },
    json={}
)

print("404 Test:", response.status_code)