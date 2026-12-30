"""Shared DeepScaler, exact-match and Countdown rewards for Miles."""

import ast
import json
import re


async def deepscaler(args, sample, **kwargs):
    """Return gated `reward` for training and raw `accuracy` for evaluation."""

    from miles.rollout.rm_hub.deepscaler import get_deepscaler_rule_based_reward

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


async def countdown(args, sample, *, return_details: bool = False, **kwargs):
    """Score a single expression against the label's `numbers` and `target` fields."""

    operators = {
        "-": r"[−–]",
        "*": r"[×·⋅]|\\(?:times|cdot)\b|(?<=[0-9)])\s*[xX]\s*(?=[0-9(])",
        "/": r"÷|\\div\b",
    }
    wrappers = [
        ("<answer>", "</answer>"),
        ("**", "**"),
        ("```", "```"),
        ("`", "`"),
        ("$$", "$$"),
        ("$", "$"),
        (r"\(", r"\)"),
        (r"\[", r"\]"),
        (r"\boxed{", "}"),
    ]

    def normalize(text: str) -> str:
        text = re.sub(r"<think>.*?<[/\\]think>", " ", text, flags=re.DOTALL).strip()
        text = re.sub(r"<\|(?:im_end|endoftext)\|>$", "", text).strip()
        for left, right in wrappers:
            if text.startswith(left) and text.endswith(right):
                text = text[len(left) : -len(right)].strip()
        if len(text) > 1024:
            return ""
        text = " ".join(text.split())
        text = re.sub(r"\\(?:left|right)\b|\\[,;!]", " ", text)
        # Expand nested LaTeX fractions from the inside out.
        while True:
            text, count = re.subn(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", text)
            if not count:
                break
        for symbol, pattern in operators.items():
            text = re.sub(pattern, symbol, text)
        # Allow products such as 5(8 - 2) without joining separate numbers.
        return re.sub(r"(?<=[0-9)]) *(?=\()|(?<=\)) *(?=[0-9])", "*", text).strip()

    def evaluate(node: ast.expr, used: list[int]) -> int:
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value > 0:
            used.append(node.value)
            return node.value
        if not isinstance(node, ast.BinOp):
            raise TypeError("Expected a positive integer or a binary operation")
        a = evaluate(node.left, used)
        b = evaluate(node.right, used)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Sub):
            if a <= b:
                raise ValueError("intermediate")
            return a - b
        if isinstance(node.op, ast.Div):
            if a % b:
                raise ValueError("intermediate")
            return a // b
        raise ValueError("operator")

    def countdown_score(item):
        label = json.loads(item.label) if isinstance(item.label, str) else item.label
        formula = normalize(item.response)
        value = None
        used = []
        if not re.fullmatch(r"[0-9+*/() -]+", formula):
            status = "format"
        else:
            try:
                value = evaluate(ast.parse(formula, mode="eval").body, used)
            except (SyntaxError, TypeError, RecursionError):
                status = "syntax"
            except ValueError as exc:
                status = str(exc)
            else:
                if sorted(used) != sorted(label["numbers"]):
                    status = "numbers"
                else:
                    status = "correct" if value == label["target"] else "target"
        correct = int(status == "correct")
        result = {"reward": correct, "accuracy": correct}
        if return_details:
            result.update(formula=formula, value=value, status=status)
        return result

    if isinstance(sample, list):
        return [countdown_score(item) for item in sample]
    return countdown_score(sample)
