import argparse
import asyncio
import sys

from anvitha_rag import BrainRAG


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a PDF into ANVITHA RAG.")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    parser.add_argument("--doc-type", default="pdf", help="Document type label")
    parser.add_argument("--tags", default="", help="Comma-separated tags")
    parser.add_argument("--quality-score", type=float, default=0.5, help="Quality score 0-1")
    parser.add_argument("--low-quality", action="store_true", help="Flag as low quality")
    parser.add_argument("--outdated", action="store_true", help="Flag as outdated")
    parser.add_argument("--primary-source", action="store_true", help="Flag as primary source")
    args = parser.parse_args()

    rag = BrainRAG()

    async def run() -> None:
        await rag.ingest_pdf(
            args.pdf_path,
            doc_type=args.doc_type,
            tags=args.tags,
            quality_score=args.quality_score,
            flags={
                "low_quality": args.low_quality,
                "outdated": args.outdated,
                "primary_source": args.primary_source,
            },
        )

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("Interrupted.")
        sys.exit(1)


if __name__ == "__main__":
    main()
