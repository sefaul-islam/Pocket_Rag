import hashlib
from pathlib import Path
from langchain_core.documents import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def compute_file_hash(file_path: Path) -> str:
    """Return a SHA-256 fingerprint of the file's contents."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def load_file(file_path: Path, root_dir: Path) -> list[Document]:
    """Load a .txt, .md, or .pdf file into LangChain Document objects."""
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return []

    # Clean relative path like "kubernetes.md" or "guides/setup.pdf"
    source = file_path.relative_to(root_dir).as_posix()
    file_hash = compute_file_hash(file_path)

    if suffix in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        return [
            Document(
                page_content=text,
                metadata={
                    "source": source,
                    "file_hash": file_hash,
                },
            )
        ]

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        docs = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": source,
                            "page": page_num,
                            "file_hash": file_hash,
                        },
                    )
                )
        return docs

    return []


def discover_files(root_dir: Path) -> list[Path]:
    """Recursively find all supported files in a directory."""
    if not root_dir.exists():
        return []
    return sorted(
        p for p in root_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )