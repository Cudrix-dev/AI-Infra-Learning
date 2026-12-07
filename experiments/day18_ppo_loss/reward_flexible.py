"""Day 18 - the reward for the traced verl run: verl's own GSM8K scorer in its 'flexible' mode (the last number in the
response is the answer) instead of the default 'strict' mode (the answer must follow '####'). Qwen2.5-0.5B-Instruct
rarely writes '####', so with 'strict' every reward is 0, every GRPO advantage is 0 and the policy loss is exactly 0
(Appendix B, run v7): the trace would show nothing. verl loads this file through reward.custom_reward_function.path."""

from verl.utils.reward_score import gsm8k


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return gsm8k.compute_score(solution_str, ground_truth, method="flexible")
