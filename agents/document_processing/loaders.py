
"""Document loader for PDF and TXT research files."""

from datetime import datetime, timezone
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)


class DocumentLoader:
    """Loads PDF and TXT files with research metadata."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

    def load(self, file_path: str) -> list:
        """Load a document and attach source and processing metadata."""

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if not path.is_file():
            raise ValueError(f"Path is not a file: {file_path}")

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format: {extension}. "
                "Supported formats: PDF and TXT."
            )

        if extension == ".pdf":
            loader = PyPDFLoader(str(path))
        else:
            loader = TextLoader(
                str(path),
                encoding="utf-8",
            )

        documents = loader.load()

        processed_at = datetime.now(timezone.utc).isoformat()
        source_path = str(path.resolve())

        for document in documents:
            document.metadata.update({
                "source": source_path,
                "file_type": extension.lstrip("."),
                "title": document.metadata.get("title") or path.stem,
                "author": document.metadata.get("author"),
                "url": None,
                "doi": None,
                "publication_date": None,
                "section": None,
                "language": None,
                "processed_at": processed_at,
                "tenant_id": None,
                "project_id": None,
            })

        return documents
