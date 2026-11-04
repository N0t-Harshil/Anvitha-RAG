"""Ingest files into the ANVITHA vault from the command line.

    python anvitha_ingest.py report.pdf notes.md
"""

import argparse
import asyncio
import sys

from anvitha_rag import BrainRAG


def main() -> None:
    parser = argparse.ArgumentParser(description="Add files to the ANVITHA vault.")
    parser.add_argument("paths", nargs="+", help="PDF, TXT or MD files")
    args = parser.parse_args()
    rag = BrainRAG()

    def show(event: dict) -> None:
        print(f"  [{event.get('stage')}] {event.get('message', '')}")

    async def run() -> None:
        await rag.initialize()
        for path in args.paths:
            print(f"Ingesting {path}")
            result = await rag.ingest(path, progress=show)
            print(f"  -> {result}")

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        sys.exit(1)


if __name__ == "__main__":
    main()
