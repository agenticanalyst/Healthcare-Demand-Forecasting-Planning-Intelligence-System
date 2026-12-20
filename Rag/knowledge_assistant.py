from Rag.retrieval.semantic_retriever import SemanticRetriever
from Rag.generation.rag_generator import RAGGenerator


class HospitalKnowledgeAssistant:

    def __init__(self):

        self.retriever = SemanticRetriever(
            top_k=3,
            similarity_threshold=0.30
        )

        self.generator = RAGGenerator()

    def ask(self, question):

        print("\nSearching hospital knowledge base...")

        retrieved_documents = self.retriever.retrieve(
            question
        )

        if not retrieved_documents:

            return {
                "answer": (
                    "I could not find relevant information "
                    "in the available hospital knowledge base."
                ),
                "sources": []
            }

        print("Relevant information retrieved.")
        print("Generating AI response...")

        result = self.generator.generate_answer(
            question,
            retrieved_documents
        )

        return result

    def display_response(self, question, result):

        print("\n" + "=" * 65)
        print("HOSPITALOPS AI - KNOWLEDGE ASSISTANT")
        print("=" * 65)

        print("\nQUESTION:")
        print(question)

        print("\nAI RESPONSE:")
        print(result["answer"])

        print("\nSOURCE REFERENCES:")

        for source in result["sources"]:

            print("Document:", source["filename"])
            print("Section:", source["section"])

            if source["page"]:
                print("Page:", source["page"])

        print("\nNote: Educational demonstration only.")
        print("Human review required before operational action.")

        print("=" * 65)


if __name__ == "__main__":

    assistant = HospitalKnowledgeAssistant()

    print("\nHOSPITALOPS AI KNOWLEDGE ASSISTANT")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nAsk your question: ").strip()

        if question.lower() == "exit":
            print("Assistant closed.")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:

            result = assistant.ask(question)

            assistant.display_response(
                question,
                result
            )

        except Exception as error:

            print("Error:", error)