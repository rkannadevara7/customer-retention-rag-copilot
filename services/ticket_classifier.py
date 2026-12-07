from services.llm_client import call_llm
import pandas as pd

import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

def run_llm(prompt_value):
    """
    LangChain adapter.

    Converts LangChain messages into
    OpenAI-style messages.
    """

    messages = []

    for message in prompt_value.to_messages():

        role_map = {
            "system": "system",
            "human": "user",
            "ai": "assistant",
        }

        messages.append(
            {
                "role":
                    role_map[
                        message.type
                    ],
                "content":
                    message.content,
            }
        )

    return call_llm(messages)

tickets = pd.read_csv(
    "data/raw/tickets.csv"
)

tickets_readable = tickets[
    ~tickets["text"]
    .str.contains(
        r"\.\.\.",
        regex=True,
        na=False,
    )
].copy()

print(
    "Readable Tickets:",
    len(tickets_readable)
)

weak_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "TICKET CLASSIFIER. Classify the ticket."
        ),
        (
            "human",
            "{ticket_text}"
        ),
    ]
)

weak_chain = (
    weak_prompt
    |
    run_llm
    |
    StrOutputParser()
)

sample_result = weak_chain.invoke(
    {
        "ticket_text":
            tickets_readable.iloc[0]["text"]
    }
)

print(sample_result)

VALID_LABELS = {
    "billing",
    "signal",
    "plan_change",
    "cancellation",
}

weak_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "TICKET CLASSIFIER. Classify the ticket."
        ),
        (
            "human",
            "{ticket_text}"
        ),
    ]
)

zero_shot_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
TICKET CLASSIFIER

You are a customer support ticket classifier.

Classify the ticket into exactly one of:

billing
signal
plan_change
cancellation

Respond with ONLY the label.

Do not explain.
Do not create new labels.
"""
        ),
        (
            "human",
            "{ticket_text}"
        ),
    ]
)

examples = pd.read_csv(
    "data/raw/few_shot_examples.csv"
)

example_text = ""

for _, row in examples.iterrows():

    example_text += (
        f"Ticket: {row['text']}\n"
        f"Label: {row['label']}\n\n"
    )

few_shot_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            f"""
TICKET CLASSIFIER

You are a customer support ticket classifier.

Classify the ticket into exactly one of:

billing
signal
plan_change
cancellation

Respond with ONLY the label.

Do not explain.
Do not create new labels.

Examples:

{example_text}
"""
        ),
        (
            "human",
            "{ticket_text}"
        ),
    ]
)

weak_chain = (
    weak_prompt
    |
    run_llm
    |
    StrOutputParser()
)

zero_shot_chain = (
    zero_shot_prompt
    |
    run_llm
    |
    StrOutputParser()
)

few_shot_chain = (
    few_shot_prompt
    |
    run_llm
    |
    StrOutputParser()
)

def evaluate_chain(chain, df):

    valid_predictions = 0
    correct_predictions = 0

    predictions = []

    for _, row in df.iterrows():

        prediction = (
            chain.invoke(
                {
                    "ticket_text":
                        row["text"]
                }
            )
            .strip()
        )

        predictions.append(prediction)

        if prediction in VALID_LABELS:

            valid_predictions += 1

            if prediction == row["true_category"]:

                correct_predictions += 1

    return (
        predictions,
        valid_predictions,
        correct_predictions,
    )

mock_llm.reset()

weak_predictions, weak_valid, weak_correct = (
    evaluate_chain(
        weak_chain,
        tickets_readable
    )
)

print(
    "\n=== WEAK PROMPT ==="
)

print(
    "Valid Labels:",
    weak_valid
)

print(
    "Correct:",
    weak_correct
)

# =====================================================
# ZERO SHOT EVALUATION
# =====================================================

mock_llm.reset()

zero_predictions, zero_valid, zero_correct = (
    evaluate_chain(
        zero_shot_chain,
        tickets_readable
    )
)

print(
    "\n=== ZERO SHOT ==="
)

print(
    "Valid Labels:",
    zero_valid
)

print(
    "Correct:",
    zero_correct
)

print(
    "Recovered Rate Limits:",
    mock_llm._state["calls"] - 146
)

# =====================================================
# FEW SHOT EVALUATION
# =====================================================

mock_llm.reset()

few_predictions, few_valid, few_correct = (
    evaluate_chain(
        few_shot_chain,
        tickets_readable
    )
)

print(
    "\n=== FEW SHOT ==="
)

print(
    "Valid Labels:",
    few_valid
)

print(
    "Correct:",
    few_correct
)

print(
    "Recovered Rate Limits:",
    mock_llm._state["calls"] - 146
)

output_df = tickets_readable[
    [
        "ticket_id",
        "true_category",
    ]
].copy()

output_df["zero_shot"] = zero_predictions

output_df["few_shot"] = few_predictions

output_df.to_csv(
    "outputs/ticket_classification.csv",
    index=False
)

print(
    "\nSaved: outputs/ticket_classification.csv"
)

# =====================================================
# MISCLASSIFIED FEW-SHOT TICKETS
# =====================================================

misclassified = output_df[
    output_df["few_shot"]
    != output_df["true_category"]
]

print(
    "\n=== FEW SHOT MISCLASSIFICATIONS ==="
)

print(
    misclassified[
        [
            "ticket_id",
            "true_category",
            "few_shot",
        ]
    ]
)

print(
    "\nTotal Misclassified:",
    len(misclassified)
)