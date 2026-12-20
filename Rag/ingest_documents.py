from Rag.document_loader import DocumentLoader
from Rag.chunker import TextChunker
from Rag.embeddings.ollama_embeddings import EmbeddingEngine
from Rag.retrieval.vector_store import VectorStore


class DocumentIngestionPipeline:

    def __init__(self):

        self.loader = DocumentLoader()
        self.chunker = TextChunker(
            chunk_size=500,
            overlap=100
        )
        self.embedding_engine = EmbeddingEngine()
        self.vector_store = VectorStore()

    def run(self):

        print("\n" + "=" * 55)
        print("HOSPITALOPS AI - DOCUMENT INGESTION")
        print("=" * 55)

        # Step 1: Load documents
        print("\nSTEP 1: LOADING DOCUMENTS")

        documents = self.loader.load_all_documents()

        if not documents:
            print("No documents found.")
            return

        # Step 2: Chunk documents
        print("\nSTEP 2: TEXT CHUNKING")

        chunks = self.chunker.process_documents(documents)

        print("Total Chunks:", len(chunks))

        # Step 3: Generate embeddings
        print("\nSTEP 3: GENERATING EMBEDDINGS")

        embedded_chunks = self.embedding_engine.generate_embeddings(
            chunks
        )

        if not embedded_chunks:
            print("No embeddings generated.")
            return

        # Step 4: Store vectors
        print("\nSTEP 4: VECTOR STORAGE")

        self.vector_store.load()

        existing_ids = {
            item["chunk_id"]
            for item in self.vector_store.vectors
        }

        new_chunks = [
            chunk for chunk in embedded_chunks
            if chunk["chunk_id"] not in existing_ids
        ]

        self.vector_store.add_documents(new_chunks)

        self.vector_store.save()

        # Final summary
        print("\n" + "=" * 55)
        print("INGESTION COMPLETED")
        print("=" * 55)

        print("Documents Loaded:", len(documents))
        print("Chunks Created:", len(chunks))
        print("Embeddings Generated:", len(embedded_chunks))
        print("New Vectors Stored:", len(new_chunks))
        print("Total Vectors:", len(self.vector_store.vectors))

        print("\nSTATUS: SUCCESS")


if __name__ == "__main__":

    pipeline = DocumentIngestionPipeline()
    pipeline.run()