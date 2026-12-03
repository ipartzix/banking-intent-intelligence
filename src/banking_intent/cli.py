import argparse
import logging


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

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("make-testset", help="build the fixed 400-message test set")
    # later: baseline, train, evaluate, plot, publish

    args = parser.parse_args(argv)

    if args.command == "make-testset":
        from banking_intent.testset import make_testset

        make_testset()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
