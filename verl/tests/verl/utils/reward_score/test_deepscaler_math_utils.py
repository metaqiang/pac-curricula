from verl.utils.reward_score.deepscaler import get_deepscaler_reward_fn
from verl.utils.reward_score.deepscaler.math_utils import extract_answer


def test_extract_answer_prefers_boxed_answers():
    assert extract_answer("Work...\n\\boxed{34}") == "34"


def test_extract_answer_reads_inline_answer_tag():
    assert extract_answer("Work...\nAnswer: $34") == "34"


def test_extract_answer_reads_multiline_final_answer_tag():
    assert extract_answer("Work...\nFinal Answer:\n\\frac{1}{2}") == "\\frac{1}{2}"


def test_extract_answer_does_not_match_prompt_instruction_text():
    prompt_only = (
        'Solve the following math problem step by step.\n\n'
        'Remember to put your answer on its own line after "Answer:".'
    )
    assert extract_answer(prompt_only) is None


def test_dapo_reward_matches_answer_tag():
    reward_fn = get_deepscaler_reward_fn(correct_reward=1.0, format_reward=0.1)
    assert reward_fn("Reasoning...\nAnswer: $34", "34") == 1.0


def test_dapo_reward_returns_format_reward_on_wrong_answer():
    reward_fn = get_deepscaler_reward_fn(correct_reward=1.0, format_reward=0.1)
    assert reward_fn("Reasoning...\nAnswer: $35", "34") == 0.1
