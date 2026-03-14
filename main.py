"""项目主入口：一次只启动一个训练实验。"""

import tyro

from grpo.train_entry import SingleRunConfig, train_single_variant


def main() -> None:
    """命令行入口。

    示例：
    - python main.py --variant on_policy_std
    - python main.py --variant off_policy_no_std --n-grpo-steps 100
    """
    cfg = tyro.cli(SingleRunConfig)
    train_single_variant(cfg)


if __name__ == "__main__":
    main()
