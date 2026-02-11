import asyncio

from anvitha_rag import BrainRAG


def main() -> None:
    rag = BrainRAG()

    async def run() -> None:
        await rag.initialize()
        rag.rebuild_indices()

    asyncio.run(run())


if __name__ == "__main__":
    main()
