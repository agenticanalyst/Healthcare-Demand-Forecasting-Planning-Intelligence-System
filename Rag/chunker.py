import re


class TextChunker:

    def __init__(self, chunk_size=180, overlap=30):

        self.chunk_size = chunk_size
        self.overlap = overlap

        if overlap >= chunk_size:
            raise ValueError(
                "Overlap must be smaller than chunk size."
            )

    def split_text(self, text):

        words = text.split()
        chunks = []

        start = 0

        while start < len(words):

            end = start + self.chunk_size

            chunk = " ".join(words[start:end])

            if chunk.strip():
                chunks.append(chunk)

            start += self.chunk_size - self.overlap

        return chunks

    def extract_sections(self, text):

        pattern = r"(SECTION\s+\d+:\s*[^\n]+)"

        parts = re.split(pattern, text, flags=re.IGNORECASE)

        sections = []

        for index in range(1, len(parts), 2):

            title = parts[index].strip()

            content = parts[index + 1].strip()

            sections.append({
                "title": title,
                "content": content
            })

        return sections

    def process_documents(self, documents):

        processed_chunks = []

        for document in documents:

            filename = document["filename"]
            file_type = document["file_type"]
            content = document["content"]

            if file_type == "TXT":

                sections = self.extract_sections(content)

                if not sections:
                    sections = [{
                        "title": "General Content",
                        "content": content
                    }]

                for section in sections:

                    chunks = self.split_text(
                        section["content"]
                    )

                    for index, chunk in enumerate(chunks):

                        processed_chunks.append({
                            "chunk_id": (
                                f"{filename}_"
                                f"{section['title']}_"
                                f"{index}"
                            ),
                            "filename": filename,
                            "section": section["title"],
                            "page": None,
                            "content": chunk
                        })

            elif file_type == "PDF":

                for page_data in content:

                    sections = self.extract_sections(
                        page_data["content"]
                    )

                    if not sections:
                        sections = [{
                            "title": "General Content",
                            "content": page_data["content"]
                        }]

                    for section in sections:

                        chunks = self.split_text(
                            section["content"]
                        )

                        for index, chunk in enumerate(chunks):

                            processed_chunks.append({
                                "chunk_id": (
                                    f"{filename}_"
                                    f"page{page_data['page']}_"
                                    f"{section['title']}_"
                                    f"{index}"
                                ),
                                "filename": filename,
                                "section": section["title"],
                                "page": page_data["page"],
                                "content": chunk
                            })

        return processed_chunks


if __name__ == "__main__":

    chunker = TextChunker()

    sample_text = """
    SECTION 1: BED CAPACITY MONITORING

    Review bed occupancy and staffed bed availability.

    SECTION 2: STAFF SCHEDULING

    Review staffing availability and workload.

    SECTION 3: LABORATORY WORKLOAD

    Monitor laboratory test volumes and technician availability.
    """

    sections = chunker.extract_sections(sample_text)

    print("SECTION-AWARE CHUNKING TEST")
    print("---------------------------")

    for section in sections:
        print("\nSection:", section["title"])
        print("Content:", section["content"])