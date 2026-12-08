"""Runnable Example 03: HuggingFace TRL `GRPOTrainer` reward-adapter smoke test.

Verifies that `SyntacticAlignmentScorer.trl_reward_func` conforms to TRL's reward-function
contract for both plain-string completions and chat-message completion payloads.

Usage:
    # 1) Dependency-free reward contract smoke test (runs anywhere in ~2 seconds)
    python examples/03_trl_grpo_smoke_test.py

    # 2) Optional live 1-step TRL GRPOTrainer micro-step (requires `trl`, `transformers`, `datasets`)
    python examples/03_trl_grpo_smoke_test.py --run-trainer
"""

from __future__ import annotations

import argparse

from flash_l2sca import FlashL2SCA, SyntacticAlignmentScorer


def run_contract_smoke_test(scorer: SyntacticAlignmentScorer) -> None:
    plain_completions = [
        "Short hook. When fuel prices jump, supermarkets pass higher costs directly to families.",
        "Thermal elevation systematically induces macromolecular denaturation across pathogenic microbial populations.",
        "",
    ]
    plain_rewards = scorer.trl_reward_func(plain_completions, prompts=["Explain inflation."] * 3)
    assert len(plain_rewards) == 3
    assert all(isinstance(r, float) and 0.0 <= r <= 1.0 for r in plain_rewards)
    assert plain_rewards[2] == 0.0

    chat_completions = [
        [{"role": "assistant", "content": plain_completions[0]}],
        [{"role": "assistant", "content": plain_completions[1]}],
    ]
    chat_rewards = scorer.trl_reward_func(chat_completions)
    assert len(chat_rewards) == 2
    assert chat_rewards[0] == plain_rewards[0]
    assert chat_rewards[1] == plain_rewards[1]

    print("[PASS] TRL reward-function contract smoke test:")
    for idx, (text, rew) in enumerate(zip(plain_completions, plain_rewards)):
        preview = (text[:68] + "...") if len(text) > 68 else (text or "<empty>")
        print(f"  completion[{idx}] reward={rew:.4f} | {preview}")


def run_optional_trl_micro_step(scorer: SyntacticAlignmentScorer) -> None:
    try:
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise SystemExit(
            "Optional --run-trainer mode requires `trl`, `transformers`, and `datasets`: "
            "pip install trl transformers datasets"
        ) from exc

    ds = Dataset.from_dict(
        {
            "prompt": [
                "Explain why boiling water makes it safe to drink.",
                "Explain why winter days are shorter than summer days.",
            ]
        }
    )
    cfg = GRPOConfig(
        output_dir="/tmp/flash_l2sca_grpo_smoke",
        max_steps=1,
        per_device_train_batch_size=2,
        num_generations=2,
        max_completion_length=24,
        logging_steps=1,
        report_to=[],
    )
    trainer = GRPOTrainer(
        model="sshleifer/tiny-gpt2",
        reward_funcs=[scorer.trl_reward_func],
        args=cfg,
        train_dataset=ds,
    )
    trainer.train()
    print("[PASS] Live 1-step TRL GRPOTrainer micro-step succeeded.")


def main() -> None:
    parser = argparse.ArgumentParser(description="TRL GRPOTrainer reward adapter smoke test.")
    parser.add_argument(
        "--run-trainer",
        action="store_true",
        help="Also run a live 1-step TRL GRPOTrainer micro-step (requires trl/transformers/datasets).",
    )
    args = parser.parse_args()

    sca = FlashL2SCA()
    scorer = SyntacticAlignmentScorer("hc3_human_qa", engine=sca, include_rhythm=True, temperature=1.0)
    run_contract_smoke_test(scorer)
    if args.run_trainer:
        run_optional_trl_micro_step(scorer)


if __name__ == "__main__":
    main()
