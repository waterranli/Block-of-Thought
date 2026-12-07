"""Official competition entry: loopback-only 27B, explicit identity, bounded 8h.

Uses the existing official runner and private token file. Does not log in.
"""
from .official_cli import main

if __name__ == "__main__":
    main(competition=True)
