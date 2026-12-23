"""Create the deterministic validation and test splits."""

import sys

from scripts.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["split", *sys.argv[1:]]))
