# Sequence score centering

Train Qwen3-4B-Base with LoRA on [DAPO Math 17K](../../tasks/dapo_math_17k/README.md) and compare AIME 2024 accuracy across three runs.

1. GSPO
2. GRPO + token score centering + MIS
3. GSPO + sequence score centering + sequence MIS

All runs use [Miles `feat/seqsc`](https://github.com/gongyisheng/miles/tree/feat/seqsc) with fully asynchronous training on eight H200s at TP=1. Two GPUs train and six run SGLang with FP8 W8A8 and an FP8 KV cache.

Set up the Miles fork in the dedicated container.

```bash
fork=https://github.com/gongyisheng/miles.git
if [[ -d /root/miles/.git ]]; then
    git -C /root/miles fetch "$fork" feat/seqsc &&
        git -C /root/miles switch --detach FETCH_HEAD
else
    git clone --depth 1 --branch feat/seqsc "$fork" /root/miles
fi
```

Download the model and datasets.

```bash
hf download Qwen/Qwen3-4B-Base --local-dir /root/models/Qwen3-4B-Base
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/datasets/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 aime-2024.jsonl --local-dir /root/datasets/aime-2024
```

Run from the repository root. Each script stops Ray, SGLang, and Python processes before launch.

```bash
bash experiments/score_centering_seq/dapo_math_17k/run.sh
```
