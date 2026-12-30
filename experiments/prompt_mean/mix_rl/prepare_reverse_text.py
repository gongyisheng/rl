"""Match DAPO's training label key in a local copy of Reverse Text."""

import json
from pathlib import Path

if __name__ == "__main__":
    datasets = Path("/root/datasets")
    source = datasets / "reverse-text/train.jsonl"
    target = datasets / "mix_rl/reverse-text.jsonl"
    target.parent.mkdir(exist_ok=True)
    with source.open(encoding="utf-8") as inputs, target.open("w", encoding="utf-8") as outputs:
        for line in inputs:
            row = json.loads(line)
            row["label"] = row.pop("ground_truth")
            outputs.write(json.dumps(row, ensure_ascii=False) + "\n")
