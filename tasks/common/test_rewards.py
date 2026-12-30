"""Test shared rewards through the installed Miles scorer."""

import asyncio
import json

import pytest
from miles.rollout.filter_hub.dynamic_sampling_filters import check_reward_nonzero_std
from miles.rollout.rm_hub import async_rm, batched_async_rm
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.types import Sample

ARGS = ImmutableNamespace(
    rm_type="deepscaler",
    custom_rm_path=CustomFunctionConfig(path="tasks.common.rewards.deepscaler"),
    reward_key="reward",
    eval_reward_key="accuracy",
    length_penalty_coeff=0.0,
)


@pytest.mark.parametrize(
    "response,label,expected",
    [
        (r"Answer: \boxed{42}", "42", 1),
        (r"Answer: \boxed{41}", "42", 0),
        (r"Answer: \boxed{\frac{1}{2}}", "0.5", 1),
        (r"Answer: \boxed{-3}", "-3", 1),
        ("The answer is 42.", "42", 0),
        ("", "42", 0),
        (r"Answer: \boxed{42}", "", 0),
        (r"First \boxed{41}, finally \boxed{42}", "42", 1),
        (r"<think>Maybe \boxed{42}</think>Answer: \boxed{41}", "42", 0),
        (r"<think>Work</think>Answer: \boxed{42}", "42", 1),
        (r"<think>Unfinished reasoning: \boxed{42}", "42", 0),
        (r"Work ###Response Answer: \boxed{42}", "42", 1),
        (r"Work <|open|>response<|sep|> Answer: \boxed{42}", "42", 1),
    ],
)
def test_reward(response, label, expected):
    sample = Sample(response=response, label=label)
    assert asyncio.run(async_rm(ARGS, sample))["accuracy"] == expected
    assert sample.response == response


def test_batch_reward():
    samples = [Sample(response=r"\boxed{42}", label=label) for label in ("42", "41")]
    expected = [
        {"reward": 0, "accuracy": 1, "answer_only": 1},
        {"reward": 0, "accuracy": 0, "answer_only": 1},
    ]
    assert asyncio.run(batched_async_rm(ARGS, samples)) == expected
    asyncio.run(batched_async_rm(ARGS, samples, inplace_set_reward_field=True))
    assert [sample.reward for sample in samples] == expected


@pytest.mark.parametrize(
    "response,label,accuracy,answer_only",
    [
        (r"Answer: \boxed{42}", "42", 1, 1),
        (r"Answer: \boxed{42}<|endoftext|>", "42", 1, 1),
        (r"Answer: \boxed{42}<|im_end|>", "42", 1, 1),
        (r"6 * 7 = 42. Answer: \boxed{42}<|endoftext|>", "42", 1, 0),
        (r"\boxed{42}", "42", 1, 1),
        (r"Answer \boxed{41}", "42", 0, 1),
        (r"The final answer is $\boxed{\frac{1}{2}}$.", "0.5", 1, 1),
        (r"**Answer:** \[\boxed{-3}\]", "-3", 1, 1),
        ("<think> \n </think>Answer: \\boxed{42}", "42", 1, 1),
        (r"</think>Answer: \boxed{42}", "42", 1, 1),
        (r"###Response Answer: \boxed{42}", "42", 1, 1),
        (r"<|open|>response<|sep|> Answer: \boxed{42}", "42", 1, 1),
        (r"\boxed{41}, \boxed{42}", "42", 1, 1),
        (r"6 * 7 = 42. Answer: \boxed{42}", "42", 1, 0),
        (r"\boxed{42} because 6 * 7 = 42.", "42", 1, 0),
        (r"<think>6 * 7 = 42.</think>Answer: \boxed{42}", "42", 1, 0),
        (r"6 * 7 = 42. ###Response Answer: \boxed{42}", "42", 1, 0),
        (r"6 * 7 = 42. Answer: \boxed{41}", "42", 0, 0),
        (r"<think>6 * 7 = 42. \boxed{42}", "42", 0, 0),
        (r"Answer: \boxed{42", "42", 0, 0),
        ("", "42", 0, 0),
        ("The answer is 42.", "42", 0, 0),
    ],
)
def test_answer_gate(response, label, accuracy, answer_only):
    sample = Sample(response=response, label=label, tokens=[11, 12], metadata={"source": "test"})
    result = asyncio.run(async_rm(ARGS, sample))
    assert result == {
        "reward": 0 if answer_only else accuracy,
        "accuracy": accuracy,
        "answer_only": answer_only,
    }
    assert sample.response == response
    assert sample.tokens == [11, 12]
    assert sample.metadata == {"source": "test"}


def test_answer_gate_batch_and_training_reward_selection():
    samples = [
        Sample(response=r"Answer: \boxed{42}", label="42"),
        Sample(response=r"6 * 7 = 42. Answer: \boxed{42}", label="42"),
        Sample(response=r"6 * 7 = 41. Answer: \boxed{41}", label="42"),
    ]
    expected = [
        {"reward": 0, "accuracy": 1, "answer_only": 1},
        {"reward": 1, "accuracy": 1, "answer_only": 0},
        {"reward": 0, "accuracy": 0, "answer_only": 0},
    ]
    assert asyncio.run(batched_async_rm(ARGS, samples)) == expected
    asyncio.run(batched_async_rm(ARGS, samples, inplace_set_reward_field=True))
    assert [sample.get_reward_value(ARGS) for sample in samples] == [0, 1, 0]
    assert [sample.reward[ARGS.eval_reward_key] for sample in samples] == [1, 1, 0]
    assert check_reward_nonzero_std(ARGS, samples[:2]).keep
    assert not check_reward_nonzero_std(ARGS, [samples[0], samples[2]]).keep


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_length_control_uses_gate_and_preserves_accuracy(version):
    from experiments.length_control import rewards

    args = ImmutableNamespace(rm_type="deepscaler", reward_key=None, rollout_max_response_len=8192)
    samples = [
        Sample(response=r"Answer: \boxed{42}", label="42", response_length=10),
        Sample(response=r"6 * 7 = 42. Answer: \boxed{42}", label="42", response_length=4096),
        Sample(response=r"6 * 7 = 41. Answer: \boxed{41}", label="42", response_length=4096),
    ]
    assert asyncio.run(getattr(rewards, version)(args, samples)) == [0, 0.9, 0]
    assert [sample.metadata["length_control_accuracy"] for sample in samples] == [1, 1, 0]


EXACT_MATCH_ARGS = ImmutableNamespace(
    rm_type=None,
    custom_rm_path=CustomFunctionConfig(path="tasks.common.rewards.exact_match"),
    reward_key="reward",
    eval_reward_key="accuracy",
)


@pytest.mark.parametrize(
    "response,expected",
    [
        ("fly can birds", 1),
        ("\n fly can birds \n<|im_end|>\n", 1),
        ("fly can birds<|endoftext|>", 1),
        ("<think>birds can fly\nreverse it</think>\nfly can birds<|im_end|>", 1),
        (r"<think>reverse it<\think>fly can birds", 1),
        ("<think></think>\n<think>check</think>\nfly can birds", 1),
        ("<think>fly can birds</think>\nbirds can fly", 0),
        ("<think>fly can birds</think><|endoftext|>", 0),
        ("<think>fly can birds", 0),
        ("<think>check</think>fly can birds\nextra", 0),
        ("<think>check</think>extra<think>check</think>fly can birds", 0),
        ("birds can fly", 0),
        ("ylf nac sdrib", 0),
        ("birds fly can", 0),
        ("fly  can birds", 0),
        ("fly birds", 0),
        ("the answer is fly can birds", 0),
        ("fly can birds\nfly can birds", 0),
        ("fly<|im_end|> can birds", 0),
        ("fly can birds<|im_end|>extra", 0),
        ("", 0),
    ],
)
def test_exact_match(response, expected):
    sample = Sample(response=response, label="fly can birds")
    result = asyncio.run(async_rm(EXACT_MATCH_ARGS, sample))
    assert result == {"reward": expected, "accuracy": expected}
    assert sample.response == response


def test_exact_match_batch_preserves_order():
    samples = [
        Sample(response="<think>reverse</think>\nfly birds", label="fly birds"),
        Sample(response="fly birds", label="swim fish can"),
        Sample(response="swim fish can", label="swim fish can"),
    ]
    assert asyncio.run(batched_async_rm(EXACT_MATCH_ARGS, samples)) == [
        {"reward": 1, "accuracy": 1},
        {"reward": 0, "accuracy": 0},
        {"reward": 1, "accuracy": 1},
    ]


COUNTDOWN_ARGS = ImmutableNamespace(
    rm_type=None,
    custom_rm_path=CustomFunctionConfig(path="tasks.common.rewards.countdown"),
    reward_key="reward",
    eval_reward_key="accuracy",
)


@pytest.mark.parametrize(
    "response,expected",
    [
        ("(3+18-4)*5", 1),
        ("(3 plus 18 minus 4) times 5", 0),
        ("5 × (18 − 4 + 3)", 1),
        ("<think>work\ncheck</think><answer>\n5 x (18+3-4)\n</answer><|im_end|>", 1),
        (r"$\boxed{(18 + 3 - 4)\times 5}$", 1),
        ("5(18+3-4)", 1),
        ("**(3+18-4)*5**", 1),
        ("5 * (18 - (4 - 3))<|endoftext|>", 1),
        ("Answer: (3 + 18 - 4) * 5", 0),
        ("(3 + 18 - 4) * 5 = 85", 0),
        ("(3 + 18 - 4) * 5 = 84", 0),
        ("(18 / 3) * 5 + 4", 0),
        ("(18 / 3) * 5 + 4 = 85", 0),
        ("(3 + 18 - 4) * 5\nFinal answer: 17 * 5", 0),
        ("<answer>(3+18-4)*5</answer><answer>85</answer>", 0),
        ("<think>\n(3+18-4)*5", 0),
        ("<answer>(3+18-4)*5", 0),
        ("(3+18-4)*5 or 17*5", 0),
        ("17 * 5", 0),
        ("85", 0),
        ("", 0),
    ],
)
def test_countdown(response, expected):
    label = json.dumps({"numbers": [5, 4, 18, 3], "target": 85})
    sample = Sample(response=response, label=label)
    result = asyncio.run(async_rm(COUNTDOWN_ARGS, sample))
    assert result == {"reward": expected, "accuracy": expected}
    assert sample.response == response


@pytest.mark.parametrize(
    "response,numbers,target,expected",
    [
        (r"\(\frac{12}{4}\cdot\left(9+6\right)\)", [4, 6, 9, 12], 45, 1),
        ("12 ÷ 4 × (9 + 6)", [4, 6, 9, 12], 45, 1),
        ("2 * (3 + 3)", [2, 3, 3], 12, 1),
        ("2 * (3 + 3)", [2, 3, 4], 12, 0),
        ("1 7 * 5", [17, 5], 85, 0),
        ("(3 / 2) * 4", [2, 3, 4], 6, 0),
        ("4 - (2 - 3)", [2, 3, 4], 5, 0),
        ("4 / (2 - 2)", [2, 2, 4], 4, 0),
        ("2 ** 3", [2, 3], 8, 0),
        ("4 // 2", [2, 4], 2, 0),
        ("sum([2,3])", [2, 3], 5, 0),
    ],
)
def test_countdown_arithmetic(response, numbers, target, expected):
    sample = Sample(response=response, label={"numbers": numbers, "target": target})
    assert asyncio.run(async_rm(COUNTDOWN_ARGS, sample)) == {"reward": expected, "accuracy": expected}


def test_countdown_batch_preserves_order():
    label = json.dumps({"numbers": [2, 5, 14, 17], "target": 24})
    samples = [
        Sample(response="17 + 5 + 2", label=label),
        Sample(response="(17 - 5) + (14 - 2)", label=label),
    ]
    assert asyncio.run(batched_async_rm(COUNTDOWN_ARGS, samples)) == [
        {"reward": 0, "accuracy": 0},
        {"reward": 1, "accuracy": 1},
    ]


def test_countdown_formula_details():
    from tasks.common.rewards import countdown

    sample = Sample(response="(18 ÷ 3) × 5 + 4", label={"numbers": [5, 4, 18, 3], "target": 85})
    assert asyncio.run(countdown(None, sample, return_details=True)) == {
        "formula": "(18 / 3) * 5 + 4",
        "value": 34,
        "status": "target",
        "reward": 0,
        "accuracy": 0,
    }
