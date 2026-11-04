"""Re-embed every topic note (run after switching the embedding model)."""

import asyncio

from anvitha_rag import BrainRAG


async def run() -> None:
    rag = BrainRAG()
    await rag.initialize()
    await rag.refresh_vault()
    notes = list(rag.vault.topics.values())
    await rag._ensure_embeddings(notes)
    print(f"Re-embedded {len(notes)} topic notes with {rag.embedder.label}.")


if __name__ == "__main__":
    asyncio.run(run())
