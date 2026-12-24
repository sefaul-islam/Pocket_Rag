import argparse
from pathlib import Path

from src.config import settings
from src.loaders import compute_file_hash, discover_files, load_file
from src.splitters import split_documents
from src.vectorstore import vector_store


def get_indexed_sources() -> dict[str, dict]:
    """Read what is currently stored in ChromaDB, grouped by source filename."""
    existing = vector_store.get(include=["metadatas"])
    by_source: dict[str, dict] = {}

    for doc_id, meta in zip(existing["ids"], existing["metadatas"]):
        meta = meta or {}
        source = meta.get("source")
        entry = by_source.setdefault(source, {"ids": [], "hash": None})
        entry["ids"].append(doc_id)
        if meta.get("file_hash"):
            entry["hash"] = meta["file_hash"]

    return by_source


def ingest_directory(data_dir: str = settings.data_dir, reset: bool = False) -> None:
    root = Path(data_dir)
    files = discover_files(root)

    if not files:
        print(f"No supported files found in '{root}'.")
        return

    indexed = get_indexed_sources()

    # Optional full rebuild (--reset)
    if reset and indexed:
        all_ids = [doc_id for entry in indexed.values() for doc_id in entry["ids"]]
        vector_store.delete(ids=all_ids)
        indexed = {}
        print(f"Reset: cleared {len(all_ids)} existing chunks.")

    current_sources = {f.relative_to(root).as_posix() for f in files}

    # 1. Remove chunks belonging to files that were deleted (or legacy paths)
    removed = 0
    for old_source, entry in indexed.items():
        if old_source not in current_sources:
            vector_store.delete(ids=entry["ids"])
            removed += len(entry["ids"])
            print(f"Removed stale source: {old_source} ({len(entry['ids'])} chunks)")

    # 2. Add new files, update modified files, skip unchanged files
    added_chunks = 0
    skipped_files = 0

    for file_path in files:
        source = file_path.relative_to(root).as_posix()
        file_hash = compute_file_hash(file_path)

        existing_entry = indexed.get(source)
        if existing_entry and existing_entry["hash"] == file_hash:
            print(f"Skipped (unchanged): {source}")
            skipped_files += 1
            continue

        # File is modified -> remove its old chunks first so no ghost chunks stay
        if existing_entry:
            vector_store.delete(ids=existing_entry["ids"])
            print(f"Updating modified file: {source}")

        documents = load_file(file_path, root)
        chunks = split_documents(documents)

        if not chunks:
            print(f"Skipped (empty): {source}")
            continue

        # Deterministic IDs prevent accidental duplicates
        ids = [f"{source}::chunk_{c.metadata['chunk_index']}" for c in chunks]
        vector_store.add_documents(chunks, ids=ids)
        added_chunks += len(chunks)
        print(f"Indexed: {source} ({len(chunks)} chunks)")

    total = len(vector_store.get(include=[])["ids"])
    print(
        f"\nDone! Added: {added_chunks} chunks | "
        f"Skipped: {skipped_files} files | "
        f"Removed: {removed} stale chunks | "
        f"Total in DB: {total}"
    )


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into PocketRAG.")
    parser.add_argument("--dir", default=settings.data_dir, help="Folder of documents")
    parser.add_argument("--reset", action="store_true", help="Clear DB before ingesting")
    args = parser.parse_args()

    ingest_directory(data_dir=args.dir, reset=args.reset)


if __name__ == "__main__":
    main()