from pathlib import Path
from pypdf import PdfReader


class DocumentLoader:

    def __init__(self, documents_path="rag/documents"):
        self.documents_path = Path(documents_path)

        self.documents_path.mkdir(
            parents=True,
            exist_ok=True
        )

    def load_txt(self, file_path):

        path = Path(file_path)

        text = path.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        return {
            "filename": path.name,
            "content": text,
            "file_type": "TXT"
        }

    def load_pdf(self, file_path):

        path = Path(file_path)

        reader = PdfReader(str(path))

        pages = []

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if text.strip():

                pages.append({
                    "page": page_number,
                    "content": text
                })

        return {
            "filename": path.name,
            "content": pages,
            "file_type": "PDF"
        }

    def load_document(self, file_path):

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {path}"
            )

        extension = path.suffix.lower()

        if extension == ".txt":
            return self.load_txt(path)

        elif extension == ".pdf":
            return self.load_pdf(path)

        else:
            raise ValueError(
                f"Unsupported file format: {extension}"
            )

    def load_all_documents(self):

        documents = []

        for file_path in self.documents_path.iterdir():

            if file_path.suffix.lower() in [".txt", ".pdf"]:

                try:

                    document = self.load_document(file_path)

                    documents.append(document)

                    print(f"Loaded: {file_path.name}")

                except Exception as error:

                    print(
                        f"Failed: {file_path.name} | {error}"
                    )

        return documents


if __name__ == "__main__":

    loader = DocumentLoader()

    documents = loader.load_all_documents()

    print("\nDOCUMENT LOADING SUMMARY")
    print("------------------------")
    print("Total Documents:", len(documents))

    for document in documents:
        print("File:", document["filename"])
        print("Type:", document["file_type"])