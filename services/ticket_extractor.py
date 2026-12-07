import json
import pandas as pd
import mock_llm

from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

from services.llm_client import call_llm

class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other",
    ]

    urgency: int = Field(
        ge=1,
        le=5,
    )

    wants_refund: bool

print(
    "\n=== PYDANTIC DEMO ==="
)

record = TicketRecord(
    subscriber_id=None,
    category="billing",
    urgency="3",
    wants_refund=True,
)

print(
    type(record.urgency),
    record.urgency,
)

try:

    TicketRecord(
        subscriber_id=None,
        category="billing",
        urgency=9,
        wants_refund=False,
    )

except ValidationError as e:

    print("\nUrgency Error")

    for error in e.errors():

        print(
            error["loc"],
            error["type"],
        )


try:

    TicketRecord(
        subscriber_id=None,
        category="refund",
        urgency=3,
        wants_refund=False,
    )

except ValidationError as e:

    print("\nCategory Error")

    for error in e.errors():

        print(
            error["loc"],
            error["type"],
        )

parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)

def run_llm(prompt_value):

    messages = []

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    for message in prompt_value.to_messages():

        messages.append(
            {
                "role":
                    role_map[message.type],
                "content":
                    message.content,
            }
        )

    return call_llm(messages)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
TICKET EXTRACTOR

Extract the ticket information.

{format_instructions}
"""
        ),
        (
            "human",
            "{ticket_text}"
        ),
    ]
).partial(
    format_instructions=
        parser.get_format_instructions()
)

tickets = pd.read_csv(
    "data/raw/tickets.csv"
)

chain = (
    prompt
    |
    run_llm
    |
    parser
)

print(
    "\n=== EXTRACTION TEST ==="
)

record = chain.invoke(
    {
        "ticket_text":
            tickets.iloc[0]["text"]
    }
)

print(record)

def extract_ticket(ticket_text):
    """
    Extract ticket with validation retries.
    """

    attempts = 0

    messages = [
        {
            "role": "system",
            "content":
                "TICKET EXTRACTOR\n\n"
                + parser.get_format_instructions()
        },
        {
            "role": "user",
            "content": ticket_text,
        },
    ]

    while attempts < 3:

        attempts += 1

        raw_response = call_llm(messages)

        try:

            parsed = parser.parse(
                raw_response
            )

            return {
                "status": "valid",
                "attempts": attempts,
                "record": parsed,
            }

        except OutputParserException as e:

            messages.append(
                {
                    "role": "assistant",
                    "content": raw_response,
                }
            )

            messages.append(
                {
                    "role": "user",
                    "content":
                        f"VALIDATION ERROR: {str(e)}"
                }
            )

    return {
        "status": "manual_review",
        "attempts": attempts,
        "record": None,
    }


mock_llm.reset()

results = []

first_attempt_valid = 0
retry_valid = 0
manual_review = 0

for _, row in tickets.iterrows():
    result = extract_ticket(
        row["text"]
    )

    results.append(
        {
            "ticket_id":
                row["ticket_id"],
            **result,
        }
    )

    if result["status"] == "valid":

        if result["attempts"] == 1:
            first_attempt_valid += 1
        else:
            retry_valid += 1

    else:
        manual_review += 1

print(
    "\n=== ATTEMPT BREAKDOWN ==="
)

print(
    "First Attempt Valid:",
    first_attempt_valid
)

print(
    "Retry Recovered:",
    retry_valid
)

print(
    "Manual Review:",
    manual_review
)

summary = pd.DataFrame(results)

print(
    "\n=== EXTRACTION SUMMARY ==="
)

print(
    summary["status"]
    .value_counts()
)

valid_records = [
    row["record"]
    for row in results
    if row["record"] is not None
]

wants_refund_count = sum(
    record.wants_refund
    for record in valid_records
)

null_subscriber_count = sum(
    record.subscriber_id is None
    for record in valid_records
)

print(
    "\n=== EXTRACTION METRICS ==="
)

print(
    "wants_refund=True:",
    wants_refund_count
)

print(
    "subscriber_id=None:",
    null_subscriber_count
)

with open(
    "outputs/ticket_extractions.jsonl",
    "w",
) as f:

    for row in results:

        output_row = {
            "ticket_id":
                row["ticket_id"],
            "status":
                row["status"],
            "attempts":
                row["attempts"],
            "record":
                None
                if row["record"] is None
                else json.loads(
                    row[
                        "record"
                    ].model_dump_json()
                ),
        }

        f.write(
            json.dumps(
                output_row
            )
            + "\n"
        )
print(
    "\nSaved: outputs/ticket_extractions.jsonl"
)

                