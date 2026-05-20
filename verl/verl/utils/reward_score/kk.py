import json
import re
from typing import Dict, Optional, Tuple

THINK_ANSWER_PATTERN = re.compile(
    r"<think>.*?</think>\s*<answer>.*?</answer>",
    re.DOTALL | re.IGNORECASE,
)


def _split_assistant_response(solution_str: str) -> str:
    """Return only the assistant response segment when a prompt prefix is present."""
    if "Assistant:" in solution_str:
        return solution_str.rsplit("Assistant:", 1)[1]
    if "<|im_start|>assistant" in solution_str:
        return solution_str.rsplit("<|im_start|>assistant", 1)[1]
    return solution_str


def extract_solution(solution_str: str) -> Tuple[Optional[str], str]:
    processed_str = _split_assistant_response(solution_str)
    answer_pattern = r"<answer>(.*?)</answer>"
    matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))
    if not matches:
        return None, processed_str
    final_answer = matches[-1].group(1).strip()
    return final_answer, processed_str


def parse_solution_text_format(solution_text: str) -> Dict[str, str]:
    status_dict = {}
    for line in solution_text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = re.search(r"\b([A-Za-z][A-Za-z'-]*)\b.*?\b(knight|knave)\b", line, re.IGNORECASE)
        if match:
            name, role = match.groups()
            status_dict[name] = role.lower()
    return status_dict


def parse_model_answer(answer_text: str, expected_names: list[str]) -> Optional[Dict[str, str]]:
    status_dict = {}
    for name in expected_names:
        pattern = re.compile(
            rf"\b{re.escape(name)}\b(?:\s+is)?\s+(?:a\s+)?\b(knight|knave)\b",
            re.IGNORECASE,
        )
        match = pattern.search(answer_text)
        if not match:
            return None
        status_dict[name] = match.group(1).lower()

    return status_dict


def validate_response_structure(processed_str: str) -> bool:
    return THINK_ANSWER_PATTERN.search(processed_str) is not None


def _normalize_ground_truth(ground_truth) -> str:
    if isinstance(ground_truth, dict):
        return ground_truth.get("solution_text_format", "")
    if isinstance(ground_truth, str):
        try:
            parsed = json.loads(ground_truth)
        except json.JSONDecodeError:
            return ground_truth
        if isinstance(parsed, dict):
            return parsed.get("solution_text_format", ground_truth)
        return ground_truth
    return str(ground_truth)


def compute_score(
    solution_str: str,
    ground_truth,
    format_reward: float = 1.0,
    correct_reward: float = 2.0,
):
    """Compute K&K format and answer score.

    Total score is the sum of:
    - format score: +format_reward / -format_reward
    - answer score: +correct_reward / -0.75 * correct_reward / -correct_reward
    """
    solution_text = _normalize_ground_truth(ground_truth)
    gt_status = parse_solution_text_format(solution_text)
    expected_names = list(gt_status.keys())

    answer_text, processed_str = extract_solution(solution_str)
    format_correct = validate_response_structure(processed_str)
    format_score = format_reward if format_correct else -abs(format_reward)

    mismatch_penalty = -0.75 * correct_reward
    invalid_answer_penalty = -correct_reward

    if not format_correct or not answer_text:
        answer_score = invalid_answer_penalty
    else:
        pred_status = parse_model_answer(answer_text, expected_names)
        if pred_status is None:
            answer_score = invalid_answer_penalty
        elif pred_status == gt_status:
            answer_score = correct_reward
        else:
            answer_score = mismatch_penalty

    return {
        "score": format_score + answer_score,
        "extra_info": {
            "format_score": format_score,
            "answer_score": answer_score,
        },
    }


def get_kk_compute_score(correct_score: float = 2.0, format_score: float = 1.0):
    return lambda solution_str, ground_truth: compute_score(
        solution_str=solution_str,
        ground_truth=ground_truth,
        format_reward=format_score,
        correct_reward=correct_score,
    )
