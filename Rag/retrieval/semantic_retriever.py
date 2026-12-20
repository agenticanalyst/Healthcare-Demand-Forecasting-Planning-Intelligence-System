from Rag.embeddings.ollama_embeddings import EmbeddingEngine
from Rag.retrieval.vector_store import VectorStore


class SemanticRetriever:

    SECTION_KEYWORDS = {
        "SECTION 1: BED CAPACITY MONITORING": [
            "bed", "beds", "occupancy", "bed capacity",
            "bed availability", "admission capacity"
        ],

        "SECTION 2: STAFFING AND SHIFT PLANNING": [
            "staff", "staffing", "staff schedule",
            "staff scheduling", "shift", "shifts",
            "doctor", "doctors", "technician",
            "technicians", "workforce", "roster"
        ],

        "SECTION 3: LABORATORY WORKLOAD MONITORING": [
            "laboratory", "lab", "lab tests",
            "test volume", "technician workload",
            "lab workload", "equipment"
        ],

        "SECTION 4: PATIENT ADMISSION AND DEMAND PLANNING": [
            "patient admission", "admissions",
            "demand forecasting", "demand forecast",
            "patient demand", "forecast demand"
        ],

        "SECTION 5: RESOURCE ALLOCATION REVIEW": [
            "resource allocation", "resource planning",
            "resource utilization", "resources",
            "capacity planning"
        ],

        "SECTION 6: AI OUTPUT, SOURCE TRACEABILITY, AND HUMAN REVIEW": [
            "ai output", "artificial intelligence",
            "human review", "source traceability",
            "ai decision", "automatically assign",
            "automatic assignment", "ai generated"
        ]
    }

    def __init__(
        self,
        top_k=3,
        similarity_threshold=0.30
    ):

        self.embedding_engine = EmbeddingEngine()
        self.vector_store = VectorStore()

        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        self.vector_store.load()

    def detect_relevant_section(self, query):

        query = query.lower()

        matched_sections = []

        for section, keywords in self.SECTION_KEYWORDS.items():

            matches = [
                keyword
                for keyword in keywords
                if keyword in query
            ]

            if matches:

                matched_sections.append(
                    (section, len(matches))
                )

        if not matched_sections:
            return None

        matched_sections.sort(
            key=lambda item: item[1],
            reverse=True
        )

        return matched_sections[0][0]

    def retrieve(self, query):

        if not query or not query.strip():
            raise ValueError("Question cannot be empty.")

        if not self.vector_store.vectors:
            print("Knowledge base is empty.")
            return []

        print("\nGenerating question embedding...")

        query_embedding = (
            self.embedding_engine.generate_embedding(query)
        )

        print("Searching relevant SOP information...")

        # Search all stored chunks before selecting top results.
        results = self.vector_store.search(
            query_embedding,
            top_k=len(self.vector_store.vectors)
        )

        # Remove results below the similarity threshold.
        relevant_results = [
            result
            for result in results
            if result["similarity"] >= self.similarity_threshold
        ]

        # Detect the question's intended SOP section.
        target_section = self.detect_relevant_section(query)

        if target_section:

            print("Detected topic:", target_section)

            section_results = [
                result
                for result in relevant_results
                if result.get("section", "").upper()
                == target_section.upper()
            ]

            # Prefer the matching section when it has
            # sufficiently relevant retrieved content.
            if section_results:
                relevant_results = section_results

        # Return only the highest-ranked relevant chunks.
        relevant_results.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        selected_results = relevant_results[:self.top_k]

        if selected_results:
            print("Relevant information retrieved.")
        else:
            print("No sufficiently relevant information found.")

        return selected_results

    def display_results(self, results):

        print("\n" + "=" * 60)
        print("HOSPITALOPS AI - RETRIEVED KNOWLEDGE")
        print("=" * 60)

        if not results:
            print("No sufficiently relevant information found.")
            return

        for index, result in enumerate(results, start=1):

            print(f"\nRESULT {index}")
            print("-" * 60)

            print("Source:", result["filename"])
            print("Section:", result.get(
                "section",
                "Section not available"
            ))

            print("Page:", result.get("page") or "Not available")

            print(
                "Similarity:",
                round(result["similarity"], 4)
            )

            print("\nContent:")
            print(result["content"])

        print("\n" + "=" * 60)


if __name__ == "__main__":

    retriever = SemanticRetriever(top_k=3)

    question = input(
        "\nAsk a Hospital Operations Question: "
    )

    results = retriever.retrieve(question)

    retriever.display_results(results)