"""Give AIME the same boxed-answer instructions as DAPO for DeepScaler grading."""

import json
from pathlib import Path


def format_prompt(question: str) -> str:
    return (
        "Solve the following math problem step by step. The last line of your response "
        "should be of the form Answer: \\boxed{$Answer} where $Answer is the answer to "
        f"the problem.\n\n{question}\n\n"
        'Remember to put your answer on its own line after "Answer:".'
    )


if __name__ == "__main__":
    source = Path("/root/datasets/aime-2024/aime-2024.jsonl")
    rows = []
    for line in source.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        message = row["prompt"][-1]
        if message["role"] != "user":
            raise ValueError("Expected the AIME question in the final user message")
        message["content"] = format_prompt(message["content"])
        rows.append(json.dumps(row, ensure_ascii=False))
    source.with_suffix(".dapo.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
