from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
import re
import mock_llm
from services.llm_client import call_llm

def chunk_text(
    text,
    size=400,
    overlap=60,
):
    """
    Assignment-specified chunking.
    """

    chunks = []

    step = size - overlap

    start = 0

    while start + overlap < len(text):

        chunks.append(
            text[
                start:
                start + size
            ]
        )

        start += step

    return chunks

policy_dir = Path(
    "data/policies"
)

policy_files = sorted(
    policy_dir.glob("*.txt")
)

all_chunks = []

print(
    "\n=== CHUNK COUNTS ==="
)

for file_path in policy_files:

    text = file_path.read_text()

    chunks = chunk_text(text)

    all_chunks.extend(chunks)

    print(
        file_path.name,
        len(chunks)
    )

print(
    "\nTOTAL CHUNKS:",
    len(all_chunks)
)

embedding_fn = (
    embedding_functions
    .SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
)

client = chromadb.Client()

collection = client.create_collection(
    name="policy_chunks",
    metadata={
        "hnsw:space": "cosine"
    },
    embedding_function=embedding_fn,
)

chunk_count = 0

for file_path in policy_files:

    text = file_path.read_text()

    chunks = chunk_text(text)

    for idx, chunk in enumerate(chunks):

        collection.add(
            ids=[
                f"{file_path.name}_{idx}"
            ],
            documents=[
                chunk
            ],
            metadatas=[
                {
                    "source":
                        file_path.name,
                    "chunk":
                        idx,
                }
            ],
        )

        chunk_count += 1

print(
    "\nChunks Stored:",
    chunk_count
)

def retrieve(
    query,
    k=3,
):
    """
    Retrieve top-k policy chunks.
    """

    result = collection.query(
        query_texts=[query],
        n_results=k,
    )

    output = []

    for metadata, document, distance in zip(
        result["metadatas"][0],
        result["documents"][0],
        result["distances"][0],
    ):

        output.append(
            {
                "source":
                    metadata["source"],
                "similarity":
                    1 - distance,
                "text":
                    document,
            }
        )

    return output

def build_collection(
    size,
    overlap,
    name,
):
    client = chromadb.Client()

    collection = client.create_collection(
        name=name,
        metadata={
            "hnsw:space": "cosine"
        },
        embedding_function=embedding_fn,
    )

    chunk_count = 0

    for file_path in policy_files:

        text = file_path.read_text()

        chunks = chunk_text(
            text,
            size=size,
            overlap=overlap,
        )

        for idx, chunk in enumerate(chunks):

            collection.add(
                ids=[
                    f"{file_path.name}_{idx}"
                ],
                documents=[
                    chunk
                ],
                metadatas=[
                    {
                        "source":
                            file_path.name,
                        "chunk":
                            idx,
                    }
                ],
            )

            chunk_count += 1

    return (
        collection,
        chunk_count,
    )

print(
    "\n=== RETRIEVAL TEST ==="
)

results = retrieve(
    "How do I cancel my Tata Play subscription?"
)

for row in results:

    print(
        row["source"],
        round(
            row["similarity"],
            3
        )
    )


eval_df = pd.read_csv(
    "data/raw/policy_eval.csv"
)

top1_hits = 0
top3_hits = 0

answerable_similarities = []
unanswerable_similarities = []

retrieval_results = []

for _, row in eval_df.iterrows():

    question = row["question"]
    expected_file = row["expected_file"]

    results = retrieve(
        question,
        k=3,
    )

    top1_source = results[0]["source"]
    top1_similarity = results[0]["similarity"]

    retrieved_sources = [
        r["source"]
        for r in results
    ]

    hit_at_3 = (
        expected_file
        in retrieved_sources
    )

    if pd.notna(expected_file):

        if top1_source == expected_file:
            top1_hits += 1

        if hit_at_3:
            top3_hits += 1

        answerable_similarities.append(
            top1_similarity
        )

    else:

        unanswerable_similarities.append(
            top1_similarity
        )

    retrieval_results.append(
        {
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "hit_at_3": hit_at_3,
        }
    )

print(
    "\n=== RETRIEVAL EVALUATION ==="
)

print(
    "Top-3 Hits:",
    top3_hits
)

print(
    "Top-1 Hits:",
    top1_hits
)

print(
    "\nAnswerable Similarity Range:"
)

print(
    round(min(answerable_similarities), 3),
    round(max(answerable_similarities), 3),
)

print(
    "Mean:",
    round(
        sum(answerable_similarities)
        / len(answerable_similarities),
        3,
    )
)

print(
    "\nUnanswerable Similarities:"
)

for value in unanswerable_similarities:
    print(round(value, 3))


policy_texts = {}

for file_path in policy_files:

    policy_texts[file_path.name] = (
        file_path.read_text()
        .lower()
    )

def keyword_baseline(question):

    question_words = (
        set(
            re.findall(
                r"[a-z]+",
                question.lower()
            )
        )
        - mock_llm.STOP
    )

    scores = []

    for filename, text in policy_texts.items():

        policy_words = (
            set(
                re.findall(
                    r"[a-z]+",
                    text
                )
            )
            - mock_llm.STOP
        )

        overlap = len(
            question_words
            & policy_words
        )

        scores.append(
            (
                filename,
                overlap
            )
        )

    scores.sort(
        key=lambda x: (
            -x[1],
            x[0]
        )
    )

    return scores[0][0]

baseline_correct = 0

for _, row in eval_df.iterrows():

    if pd.isna(
        row["expected_file"]
    ):
        continue

    prediction = keyword_baseline(
        row["question"]
    )

    if prediction == row["expected_file"]:
        baseline_correct += 1

print(
    "\n=== KEYWORD BASELINE ==="
)

print(
    "Top-1 Correct:",
    baseline_correct
)

REJECTION_THRESHOLD = (
    0.334 + 0.304
) / 2

print(
    "\n=== THRESHOLD ==="
)

print(
    "Threshold:",
    round(
        REJECTION_THRESHOLD,
        3
    )
)

print(
    "Lowest Answerable:",
    0.334
)

print(
    "Highest Unanswerable:",
    0.304
)

def answer(question):
    """
    Grounded policy answer.
    """

    results = retrieve(
        question,
        k=3,
    )

    best_similarity = (
        results[0]["similarity"]
    )

    if best_similarity < REJECTION_THRESHOLD:

        return (
            "I don't have enough information to answer that.",
            [],
            best_similarity,
        )

    context_parts = []

    for item in results:

        context_parts.append(
            f"[{item['source']}]\n"
            f"{item['text']}"
        )

    context = "\n\n".join(
        context_parts
    )

    response = call_llm(
        [
            {
                "role": "system",
                "content":
                    "POLICY ASSISTANT\n\n"
                    "Answer using ONLY the context below and "
                    "say you do not have enough information otherwise."
            },
            {
                "role": "user",
                "content":
                    f"CONTEXT:\n"
                    f"{context}\n\n"
                    f"QUESTION:\n"
                    f"{question}"
            },
        ]
    )

    return (
        response,
        [r["source"] for r in results],
        best_similarity,
    )

print(
    "\n=== UNANSWERABLE TEST ==="
)

answer_text, _, score = answer(
    "Who won the cricket world cup final?"
)

print(
    "Similarity:",
    round(score, 3)
)

print(answer_text)

print(
    "\n=== ANSWERABLE TEST ==="
)

answer_text, sources, score = answer(
    "What happens if my automatic payment does not go through twice?"
)

print(
    "Similarity:",
    round(score, 3)
)

print(
    "Sources:",
    sources
)

print(answer_text)

def ungrounded_answer(question):

    return call_llm(
        [
            {
                "role": "system",
                "content":
                    "POLICY ASSISTANT. "
                    "Answer the question."
            },
            {
                "role": "user",
                "content": question,
            },
        ]
    )

rag_results = []

grounded_success = 0
fallback_count = 0

for _, row in eval_df.iterrows():

    grounded_answer_text, sources, similarity = (
        answer(
            row["question"]
        )
    )

    ungrounded_answer_text = (
        ungrounded_answer(
            row["question"]
        )
    )

    top1_source = (
        sources[0]
        if sources
        else None
    )

    hit_at_3 = (
        row["expected_file"]
        in sources
        if pd.notna(
            row["expected_file"]
        )
        else False
    )
    expected_fact = row["expected_fact"]

    if pd.notna(expected_fact):

        if (
            str(expected_fact).lower()
            in grounded_answer_text.lower()
        ):
            grounded_success += 1

    else:

        if (
            grounded_answer_text
            ==
            "I don't have enough information to answer that."
        ):
            fallback_count += 1

    rag_results.append(
        {
            "question":
                row["question"],

            "expected_file":
                row["expected_file"],

            "top1_source":
                top1_source,

            "top1_similarity":
                similarity,

            "hit_at_3":
                hit_at_3,

            "grounded_answer":
                grounded_answer_text,

            "ungrounded_answer":
                ungrounded_answer_text,
        }
    )

rag_df = pd.DataFrame(
    rag_results
)

rag_df.to_csv(
    "outputs/rag_eval.csv",
    index=False,
)

print(
    "\nSaved: outputs/rag_eval.csv"
)

print(
    "\n=== GROUNDED EVALUATION ==="
)

print(
    "Grounded Facts Found:",
    grounded_success
)

print(
    "Fallback Answers:",
    fallback_count
)

small_collection, small_chunk_count = (
    build_collection(
        200,
        30,
        "policy_chunks_small",
    )
)

print(
    "\n=== SMALL CHUNK EXPERIMENT ==="
)

print(
    "Chunk Count:",
    small_chunk_count
)

def retrieve_small(
    query,
    k=3,
):
    result = small_collection.query(
        query_texts=[query],
        n_results=k,
    )

    output = []

    for metadata, document, distance in zip(
        result["metadatas"][0],
        result["documents"][0],
        result["distances"][0],
    ):

        output.append(
            {
                "source":
                    metadata["source"],
                "similarity":
                    1 - distance,
                "text":
                    document,
            }
        )

    return output

small_top3_fact = 0

for _, row in eval_df.iterrows():

    if pd.isna(row["expected_fact"]):
        continue

    results = retrieve_small(
        row["question"],
        k=3,
    )

    expected_fact = str(
        row["expected_fact"]
    ).lower()

    combined_text = " ".join(
        r["text"].lower()
        for r in results
    )

    if expected_fact in combined_text:
        small_top3_fact += 1

print(
    "Top-3 Fact Coverage:",
    small_top3_fact
)

def answer_small(question):

    results = retrieve_small(
        question,
        k=3,
    )

    best_similarity = (
        results[0]["similarity"]
    )

    if best_similarity < REJECTION_THRESHOLD:

        return (
            "I don't have enough information to answer that."
        )

    context_parts = []

    for item in results:

        context_parts.append(
            f"[{item['source']}]\n"
            f"{item['text']}"
        )

    context = "\n\n".join(
        context_parts
    )

    return call_llm(
        [
            {
                "role": "system",
                "content":
                    "POLICY ASSISTANT\n\n"
                    "Answer using ONLY the context below."
            },
            {
                "role": "user",
                "content":
                    f"CONTEXT:\n"
                    f"{context}\n\n"
                    f"QUESTION:\n"
                    f"{question}"
            },
        ]
    )

small_grounded_facts = 0

for _, row in eval_df.iterrows():

    if pd.isna(
        row["expected_fact"]
    ):
        continue

    response = answer_small(
        row["question"]
    )

    expected_fact = str(
        row["expected_fact"]
    ).lower()

    if expected_fact in response.lower():

        small_grounded_facts += 1

print(
    "Grounded Facts Found:",
    small_grounded_facts
)
