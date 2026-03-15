from grpo.drgrpo_grader import r1_zero_reward_fn


def test_r1_zero_accepts_newline_between_tags():
    gt = "Solution steps...\n#### 72"
    response = "reasoning </think>\n<answer>72</answer>"

    reward = r1_zero_reward_fn(response, gt)

    assert reward["format_reward"] == 1.0
    assert reward["answer_reward"] == 1.0
    assert reward["reward"] == 1.0


def test_r1_zero_matches_gsm8k_hash_answer():
    gt = (
        "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
        "Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n"
        "#### 72"
    )
    response = "thoughts </think> <answer>72</answer>"

    reward = r1_zero_reward_fn(response, gt)

    assert reward["reward"] == 1.0
