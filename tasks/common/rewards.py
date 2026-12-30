"""Shared DeepScaler and exact-match rewards for Miles."""

import re

from miles.rollout.rm_hub.deepscaler import get_deepscaler_rule_based_reward


async def deepscaler(args, sample, **kwargs):
    """Return gated `reward` for training and raw `accuracy` for evaluation."""

    def is_answer_only(response: str) -> bool:
        """Check for boxed answers with only labels or formatting outside the boxes."""
        outside = []
        cursor = 0
        found_box = False
        while match := re.search(r"\\boxed\s*\{", response[cursor:]):
            start = cursor + match.start()
            content_start = cursor + match.end()
            outside.append(response[cursor:start])
            # Balance nested LaTeX braces, ignoring escaped braces such as \{.
            depth = 1
            for brace in re.finditer(r"\\.|[{}]", response[content_start:]):
                if brace.group() == "{":
                    depth += 1
                elif brace.group() == "}":
                    depth -= 1
                if depth == 0:
                    cursor = content_start + brace.end()
                    break
            else:
                return False
            found_box = True

        if not found_box:
            return False
        outside.append(response[cursor:])
        remainder = "".join(outside)
        # Miles session rollouts can retain Qwen's end-of-text or end-of-turn token.
        for marker in ("<think>", "</think>", "###Response", "<|open|>response<|sep|>", "<|endoftext|>", "<|im_end|>"):
            remainder = remainder.replace(marker, "")
        remainder = re.sub(r"\b(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\b", "", remainder, flags=re.IGNORECASE)
        return all(char.isspace() or char in r".,:;!?$\()[]{}*_`#" for char in remainder)

    def deepscaler_score(item) -> dict[str, int]:
        response = item.response
        # Upstream requires a reasoning-end marker even for non-thinking models.
        # Prefix only the scorer's input; leave generated text and token IDs intact.
        # Existing thinking responses retain upstream's final-segment semantics.
        if not any(marker in response for marker in ("</think>", "###Response", "<|open|>response<|sep|>", "<think>")):
            response = "</think>" + response
        accuracy = get_deepscaler_rule_based_reward(response, item.label)
        answer_only = is_answer_only(item.response)
        return {
            "reward": 0 if answer_only else accuracy,
            "accuracy": accuracy,
            "answer_only": int(answer_only),
        }

    if isinstance(sample, list):
        return [deepscaler_score(item) for item in sample]
    return deepscaler_score(sample)


async def exact_match(args, sample, **kwargs):
    """Compare the answer outside completed thinking blocks with the label."""

    def exact_match_score(item) -> dict[str, int]:
        response = re.sub(r"<think>.*?<[/\\]think>", "", item.response, flags=re.DOTALL).strip()
        # Miles can retain the final Qwen stop token in the decoded response.
        for stop in ("<|im_end|>", "<|endoftext|>"):
            if response.endswith(stop):
                response = response.removesuffix(stop).rstrip()
                break
        correct = int(bool(response) and response == item.label)
        return {"reward": correct, "accuracy": correct}

    if isinstance(sample, list):
        return [exact_match_score(item) for item in sample]
    return exact_match_score(sample)
