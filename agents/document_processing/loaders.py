
"""Document loader for PDF and TXT research files."""

import json
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)


class DocumentLoader:
    """Loads research files and attaches curated metadata."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

    def __init__(self, metadata_path=None):
        project_root = Path(__file__).resolve().parents[2]

        self.knowledge_base_path = project_root / "knowledge_base"

        self.metadata_path = (
            Path(metadata_path)
            if metadata_path
            else self.knowledge_base_path / "metadata.json"
        )

        self.metadata_registry = self._load_metadata()

    def _load_metadata(self):
        """Load curated research metadata from JSON."""

        if not self.metadata_path.exists():
            return {}

        with self.metadata_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("Metadata JSON must contain an object.")

        return data

    def _get_curated_metadata(self, path):
        """Find metadata using the file's relative knowledge-base path."""

        try:
            relative_path = path.resolve().relative_to(
                self.knowledge_base_path.resolve()
            )
        except ValueError:
            return {}

        key = relative_path.as_posix()

        return self.metadata_registry.get(key, {})

    @staticmethod
    def _build_citation(curated):
        """Build a readable citation from available metadata."""

        authors = curated.get("authors") or []
        title = curated.get("title")
        year = curated.get("publication_year")
        doi = curated.get("doi")
        url = curated.get("url")

        if not any([authors, title, year, doi, url]):
            return None

        if isinstance(authors, list):
            author_text = (
                ", ".join(str(author) for author in authors)
                if authors
                else "Unknown author"
            )
        else:
            author_text = str(authors).strip() or "Unknown author"

        year_text = str(year) if year else "n.d."
        title_text = title or "Untitled document"

        citation = f"{author_text} ({year_text}). {title_text}."

        if doi:
            citation += f" DOI: {doi}"
        elif url:
            citation += f" URL: {url}"

        return citation

    def load(self, file_path: str) -> list:
        """Load a document and attach research metadata."""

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
            loader = TextLoader(str(path), encoding="utf-8")

        documents = loader.load()

        if not documents:
            raise ValueError("No content was extracted from the document.")

        processed_at = datetime.now(timezone.utc).isoformat()
        source_path = str(path.resolve())

        curated = self._get_curated_metadata(path)

        # Normalize missing authors to an empty string.
        authors = curated.get("authors") or ""

        if isinstance(authors, list):
            authors = [
                str(author)
                for author in authors
                if author
            ]
            author_text = ", ".join(authors) if authors else None
        else:
            authors = str(authors).strip()
            author_text = authors or None

        citation = self._build_citation(curated)

        for document in documents:
            document.metadata.update({
                "source": source_path,
                "file_type": extension.lstrip("."),

                "title": (
                    curated.get("title")
                    or document.metadata.get("title")
                    or path.stem
                ),

                "author": (
                    author_text
                    or document.metadata.get("author")
                ),

                "authors": authors,
                "doi": curated.get("doi"),
                "url": curated.get("url"),

                "publication_year": curated.get("publication_year"),
                "publication_date": curated.get("publication_date"),

                "topic": curated.get("topic"),
                "language": curated.get("language"),

                # Citation metadata
                "citation": citation,
                "citation_title": curated.get("title"),
                "citation_authors": authors,
                "citation_year": curated.get("publication_year"),
                "citation_doi": curated.get("doi"),
                "citation_url": curated.get("url"),

                # Additional document metadata
                "section": None,
                "processed_at": processed_at,
                "tenant_id": None,
                "project_id": None,
            })

        return documents
