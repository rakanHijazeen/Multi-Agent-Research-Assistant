
"""Document loader for PDF and TXT research files."""

from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)


class DocumentLoader:
    """Loads PDF and TXT files using LangChain document loaders."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

    def load(self, file_path: str) -> list:
        """Load a document and return LangChain Document objects."""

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
                encoding="utf-8"
            )

        documents = loader.load()

        for document in documents:
            document.metadata["source"] = str(path.resolve())
            document.metadata["file_type"] = extension.lstrip(".")

        return documents
