import argparse
import logging
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(
        prog="banking-intent",
        description="Banking Intent Intelligence - Banking77 intent classification.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="banking-intent 0.1.0",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "make-testset",
        help="build the fixed 400-message test set",
    )

    baseline = sub.add_parser(
        "baseline",
        help="score Gemini on the 400-message test set",
    )
    baseline.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only score N new messages",
    )

    train_p = sub.add_parser("train", help="LoRA fine-tune Qwen3-0.6B on Banking77")
    train_p.add_argument(
        "--frac", type=float, default=1.0, help="share of training data to use"
    )
    train_p.add_argument("--epochs", type=float, default=3)
    train_p.add_argument("--lr", type=float, default=2e-4)
    train_p.add_argument("--seed", type=int, default=42)
    train_p.add_argument("--out", type=Path, default=Path("outputs/lora_100"))
    train_p.add_argument(
        "--oos", type=Path, default=None, help="file of out-of-scope lines (adds label 78)"
    )
    
    eval_p = sub.add_parser(
        "evaluate", help="score a LoRA adapter on the 400-message test set"
    )
    eval_p.add_argument("--adapter", type=Path, required=True)
    eval_p.add_argument(
        "--name", required=True, help="run name, e.g. 100 -> results/lora_100.json"
    )
    eval_p.add_argument("--batch", type=int, default=32)

    args = parser.parse_args(argv)

    if args.command == "make-testset":
        from banking_intent.testset import make_testset

        make_testset()

    elif args.command == "baseline":
        from banking_intent.baseline import run_baseline

        run_baseline(limit=args.limit)

    elif args.command == "train":
        from banking_intent.train import run_train

        run_train(
            frac=args.frac,
            epochs=args.epochs,
            lr=args.lr,
            out=args.out,
            seed=args.seed,
            oos_path=args.oos,
        )

    elif args.command == "evaluate":
        from banking_intent.eval import run_eval

        run_eval(adapter=args.adapter, name=args.name, batch=args.batch)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
