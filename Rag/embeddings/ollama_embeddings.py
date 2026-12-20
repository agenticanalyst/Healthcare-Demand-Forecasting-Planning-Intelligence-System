import ollama


class EmbeddingEngine:

    def __init__(self, model="nomic-embed-text"):

        self.model = model

    def generate_embedding(self, text):

        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        response = ollama.embeddings(
            model=self.model,
            prompt=text
        )

        return response["embedding"]

    def generate_embeddings(self, chunks):

        embedded_chunks = []

        for index, chunk in enumerate(chunks):

            try:

                embedding = self.generate_embedding(
                    chunk["content"]
                )

                embedded_chunks.append({
                    **chunk,
                    "embedding": embedding
                })

                print(
                    f"Generated embedding: {index + 1}/{len(chunks)}"
                )

            except Exception as error:

                print(
                    f"Embedding failed for chunk {index + 1}: {error}"
                )

        return embedded_chunks


if __name__ == "__main__":

    engine = EmbeddingEngine()

    sample_text = """
    Hospital bed management involves monitoring
    bed availability and admission demand.
    """

    embedding = engine.generate_embedding(sample_text)

    print("\nEMBEDDING ENGINE TEST")
    print("---------------------")
    print("Model:", engine.model)
    print("Vector Dimensions:", len(embedding))
    print("First 5 Values:", embedding[:5])
    print("Status: SUCCESS")