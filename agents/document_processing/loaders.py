
"""Document loader for PDF and TXT research files."""

from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document


class DocumentLoader:
    """Loads PDF and TXT files as LangChain Document objects."""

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

        source = str(path.resolve())

        if extension == ".pdf":
            reader = PdfReader(str(path))
            documents = []

            for page_number, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""

                document = Document(
                    page_content=page_text,
                    metadata={
                        "source": source,
                        "file_type": "pdf",
                        "page": page_number,
                    },
                )

                documents.append(document)

            return documents

        text = path.read_text(encoding="utf-8")

        document = Document(
            page_content=text,
            metadata={
                "source": source,
                "file_type": "txt",
            },
        )

        return [document]
