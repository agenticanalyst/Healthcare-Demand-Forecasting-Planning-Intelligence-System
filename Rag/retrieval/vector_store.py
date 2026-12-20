import json
import numpy as np
from pathlib import Path


class VectorStore:

    def __init__(self, storage_path="Rag/embeddings/vector_database.json"):

        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.vectors = []

    def add_documents(self, documents):

        for document in documents:

            self.vectors.append({
                "chunk_id": document["chunk_id"],
                "filename": document["filename"],
                "section": document.get(
                    "section",
                    "Section not available"
                ),
                "page": document.get("page"),
                "content": document["content"],
                "embedding": document["embedding"]
            })

        print(f"Added {len(documents)} vectors.")

    def save(self):

        with open(
            self.storage_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.vectors,
                file,
                ensure_ascii=False
            )

        print("Vector database saved successfully.")

    def load(self):

        if not self.storage_path.exists():
            print("No existing vector database found.")
            return

        with open(
            self.storage_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.vectors = json.load(file)

        print(f"Loaded {len(self.vectors)} vectors.")

    def search(self, query_embedding, top_k=3):

        if not self.vectors:
            return []

        query = np.array(
            query_embedding,
            dtype=np.float32
        )

        query_norm = np.linalg.norm(query)

        if query_norm == 0:
            raise ValueError("Query embedding cannot be zero.")

        results = []

        for document in self.vectors:

            vector = np.array(
                document["embedding"],
                dtype=np.float32
            )

            vector_norm = np.linalg.norm(vector)

            if vector_norm == 0:
                continue

            similarity = np.dot(
                query,
                vector
            ) / (query_norm * vector_norm)

            results.append({
                "chunk_id": document["chunk_id"],
                "filename": document["filename"],
                "section": document.get(
                    "section",
                    "Section not available"
                ),
                "page": document.get("page"),
                "content": document["content"],
                "similarity": float(similarity)
            })

        results.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        return results[:top_k]


if __name__ == "__main__":

    store = VectorStore()

    print("\nVECTOR STORE TEST")
    print("-----------------")

    sample_embedding = np.random.rand(768).tolist()

    sample_document = {
        "chunk_id": "test_001",
        "filename": "hospital_sop.txt",
        "section": "SECTION 1: BED CAPACITY MONITORING",
        "page": None,
        "content": "Hospital bed management and resource planning.",
        "embedding": sample_embedding
    }

    store.add_documents([sample_document])

    store.save()

    store.load()

    results = store.search(
        sample_embedding,
        top_k=1
    )

    print("\nSEARCH RESULTS:")

    for result in results:
        print("Filename:", result["filename"])
        print("Section:", result["section"])
        print("Similarity:", round(result["similarity"], 4))

    print("\nStatus: SUCCESS")