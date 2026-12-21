"""Command line: `train` fits the model, `test` scores it, `trace` measures Imja for the page."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="imja-lake", description=__doc__)
    parser.add_argument("command", choices=["train", "test", "trace"])
    command = parser.parse_args().command

    from . import story

    {"train": story.fit, "test": story.test, "trace": story.trace}[command]()


if __name__ == "__main__":
    main()
