"""Render Qwen math chats once so Miles can read both tasks as plain text."""

import json
from pathlib import Path

from transformers import AutoTokenizer


def prepare_math(tokenizer, source: Path, target: Path) -> None:
    with source.open(encoding="utf-8") as inputs, target.open("w", encoding="utf-8") as outputs:
        for line in inputs:
            row = json.loads(line)
            prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
            outputs.write(json.dumps({"prompt": prompt, "ground_truth": row["label"]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("/root/models/Qwen3-30B-A3B-Base")
    datasets = Path("/root/datasets")
    output = datasets / "mix_rl"
    output.mkdir(exist_ok=True)
    for name in ("dapo-math-17k", "aime-2024"):
        prepare_math(tokenizer, datasets / name / f"{name}.jsonl", output / f"{name}.jsonl")
