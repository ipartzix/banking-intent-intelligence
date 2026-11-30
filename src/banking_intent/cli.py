import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="banking-intent",
        description="Banking Intent Intelligence - Banking77 intent classification.",
    )

    parser.add_argument(
        "--version",
        action="version",
        version="banking-intent 0.1.0",
    )

    parser.parse_args()


if __name__ == "__main__":
    main()
