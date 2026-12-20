import ollama
import re

from Rag.generation.answer_validator import AnswerValidator


class RAGGenerator:

    def __init__(self, model="llama3.2:1b"):

        self.model = model

        self.validator = AnswerValidator(
            minimum_overlap=0.35
        )

        self.stopwords = {
            "the", "a", "an", "is", "are", "was", "were",
            "be", "been", "being", "to", "of", "and", "or",
            "in", "on", "at", "for", "with", "by", "from",
            "as", "that", "this", "these", "those", "it",
            "its", "their", "they", "them", "should", "must",
            "can", "could", "would", "will", "may", "might",
            "how", "what", "when", "where", "why", "which",
            "who", "do", "does", "did", "have", "has", "had",
            "not", "if", "then", "than", "into", "about",
            "hospital", "please", "explain", "describe"
        }

        self.refusal_patterns = [
            r"does not provide sufficient information",
            r"does not contain sufficient information",
            r"not explicitly support",
            r"cannot answer this question",
            r"information is insufficient",
            r"no information provided",
            r"there is no information",
            r"not enough information"
        ]

        # Topics covered by the current educational SOP.
        # These are topic boundaries, not hospital policies.
        self.supported_topics = {
            "bed": [
                "bed", "beds", "occupancy", "bed capacity",
                "bed availability"
            ],
            "staffing": [
                "staff", "staffing", "roster", "shift",
                "doctor", "technician", "workforce"
            ],
            "laboratory": [
                "laboratory", "lab", "test volume",
                "lab workload", "equipment"
            ],
            "demand": [
                "forecast", "forecasting", "admission",
                "demand", "patient demand"
            ],
            "resource": [
                "resource", "resources", "capacity planning",
                "resource allocation"
            ],
            "ai_review": [
                "ai-generated", "ai generated",
                "artificial intelligence",
                "human review", "source traceability",
                "ai output"
            ]
        }

        # Topics not documented in the current SOP.
        self.unsupported_topics = [
            "evacuation",
            "emergency evacuation",
            "fire evacuation",
            "fire safety",
            "disaster response",
            "earthquake procedure",
            "emergency response",
            "code blue",
            "infection treatment",
            "medication dosage"
        ]

    # --------------------------------------------------
    # STEP 1: PREPARE CONTEXT
    # --------------------------------------------------

    def prepare_context(self, retrieved_documents):

        context_parts = []
        sources = []

        for document in retrieved_documents:

            section = document.get(
                "section",
                "Section not available"
            )

            content = document.get(
                "content", ""
            ).strip()

            if not content:
                continue

            context_parts.append(
                f"""
SECTION: {section}

CONTENT:
{content}
"""
            )

            source = {
                "filename": document["filename"],
                "section": section,
                "page": document.get("page")
            }

            if source not in sources:
                sources.append(source)

        return "\n".join(context_parts), sources

    # --------------------------------------------------
    # STEP 2: TOPIC SUPPORT CHECK
    # --------------------------------------------------

    def check_unsupported_topic(self, question):

        question_lower = question.lower()

        for topic in self.unsupported_topics:

            if topic in question_lower:
                return True

        return False

    # --------------------------------------------------
    # STEP 3: CHECK QUESTION RELEVANCE
    # --------------------------------------------------

    def check_question_relevance(
        self,
        question,
        retrieved_documents
    ):

        question_words = set(
            re.findall(r"\b[a-zA-Z]+\b", question.lower())
        )

        question_words = {
            word for word in question_words
            if word not in self.stopwords
            and len(word) > 2
        }

        if not question_words:
            return False

        source_text = " ".join(
            document.get("content", "")
            + " "
            + document.get("section", "")
            for document in retrieved_documents
        )

        source_words = set(
            re.findall(
                r"\b[a-zA-Z]+\b",
                source_text.lower()
            )
        )

        matching_words = question_words.intersection(
            source_words
        )

        relevance = (
            len(matching_words) / len(question_words)
        )

        print(
            "\nQuestion-source keyword coverage:",
            round(relevance, 3)
        )

        return relevance >= 0.25

    # --------------------------------------------------
    # STEP 4: DETECT UNNECESSARY REFUSALS
    # --------------------------------------------------

    def is_unnecessary_refusal(self, answer):

        return any(
            re.search(
                pattern,
                answer,
                re.IGNORECASE
            )
            for pattern in self.refusal_patterns
        )

    # --------------------------------------------------
    # STEP 5: EXTRACTIVE FALLBACK
    # --------------------------------------------------

    def extractive_fallback(self, retrieved_documents):

        fallback_parts = []

        for document in retrieved_documents:

            section = document.get(
                "section",
                "Section not available"
            )

            content = document.get(
                "content", ""
            ).strip()

            if content:

                fallback_parts.append(
                    f"{section}:\n{content}"
                )

        if not fallback_parts:

            return (
                "The available knowledge base does not "
                "contain sufficient information."
            )

        return (
            "The following information is directly "
            "available in the retrieved SOP:\n\n"
            + "\n\n".join(fallback_parts)
        )

    # --------------------------------------------------
    # STEP 6: UNSUPPORTED RESPONSE
    # --------------------------------------------------

    def unsupported_response(self):

        return {
            "answer": (
                "I could not find a supported procedure "
                "for this question in the available "
                "hospital knowledge base.\n\n"
                "The system must not invent hospital "
                "policies, emergency procedures, or "
                "operational instructions.\n\n"
                "Please refer to the institution's "
                "officially approved policy."
            ),
            "sources": [],
            "generation_method": "Unsupported question",
            "validation": None
        }

    # --------------------------------------------------
    # STEP 7: GENERATE ANSWER
    # --------------------------------------------------

    def generate_answer(self, question, retrieved_documents):

        # No retrieved documents
        if not retrieved_documents:

            return self.unsupported_response()

        # Explicit unsupported-topic check
        if self.check_unsupported_topic(question):

            print(
                "\nUnsupported topic detected."
            )

            return self.unsupported_response()

        # Relevance check
        if not self.check_question_relevance(
            question,
            retrieved_documents
        ):

            return self.unsupported_response()

        context, sources = self.prepare_context(
            retrieved_documents
        )

        if not context.strip():

            return {
                "answer": "No usable source content was retrieved.",
                "sources": [],
                "generation_method": "No context",
                "validation": None
            }

        # --------------------------------------------------
        # PROMPT
        # --------------------------------------------------

        prompt = f"""
You are HospitalOps AI, an educational hospital
operations knowledge assistant.

Answer using ONLY the supplied SOP content.

QUESTION:
{question}

SOURCE INFORMATION:
{context}

INSTRUCTIONS:

1. Read all supplied sections carefully.
2. Identify the sections that directly answer the question.
3. Combine relevant information when necessary.
4. Use only facts explicitly present in the sources.
5. Do not mix unrelated topics.
6. Never invent policies or procedures.
7. Do not add general knowledge.
8. Do not refuse if the source contains the answer.
9. If the sources do not answer the question,
   clearly state that information is unavailable.
10. Do not make clinical or patient-level decisions.
11. Keep the answer clear and structured.

The SOP is educational and illustrative,
not an approved hospital policy.

Human review is required before operational action.

ANSWER:
"""

        try:

            print("\nGenerating AI response...")

            response = ollama.chat(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a factual document assistant. "
                            "Use only supplied source information. "
                            "Never invent facts or procedures."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                options={
                    "temperature": 0,
                    "num_predict": 400
                }
            )

            answer = response["message"]["content"].strip()

            # Detect unnecessary refusals
            if self.is_unnecessary_refusal(answer):

                print(
                    "\nUnnecessary refusal detected."
                )

                answer = self.extractive_fallback(
                    retrieved_documents
                )

                return {
                    "answer": answer,
                    "sources": sources,
                    "generation_method": "Extractive fallback",
                    "validation": None
                }

            # Validate answer
            validation = self.validator.validate_answer(
                answer,
                retrieved_documents
            )

            print("\nANSWER VALIDATION")
            print("-----------------")

            print(
                "Lexical support check:",
                validation["is_valid"]
            )

            for item in validation["validation_scores"]:

                print(
                    f"Score: {item['score']} | "
                    f"Supported: {item['supported']}"
                )

            # Unsupported claims
            if not validation["is_valid"]:

                print(
                    "\nPotentially unsupported claims detected."
                )

                print(
                    "Using original retrieved SOP content."
                )

                answer = self.extractive_fallback(
                    retrieved_documents
                )

                generation_method = "Extractive fallback"

            else:

                generation_method = "LLM generated"

        except Exception as error:

            print("\nGeneration error:", error)

            answer = self.extractive_fallback(
                retrieved_documents
            )

            generation_method = "Extractive fallback"
            validation = None

        return {
            "answer": answer,
            "sources": sources,
            "generation_method": generation_method,
            "validation": validation
        }


# ======================================================
# STANDALONE TEST
# ======================================================

if __name__ == "__main__":

    generator = RAGGenerator()

    sample_question = (
        "How should AI-generated forecasts be reviewed?"
    )

    sample_documents = [

        {
            "filename": "hospital_operations_sop_educational.txt",
            "section": "SECTION 4: PATIENT ADMISSION AND DEMAND PLANNING",
            "page": None,
            "content": (
                "Review aggregate demand forecasts alongside "
                "recent operational information. Confirm the "
                "forecast horizon and distinguish period totals "
                "from weekly or daily values. Review forecast "
                "uncertainty, data quality, missing values, and "
                "known events that may affect demand."
            )
        },

        {
            "filename": "hospital_operations_sop_educational.txt",
            "section": "SECTION 5: RESOURCE ALLOCATION REVIEW",
            "page": None,
            "content": (
                "Collect the latest authorized capacity inputs. "
                "Review forecast demand and resource estimates "
                "together. Identify possible pressure points. "
                "Document uncertainty, assumptions, and missing "
                "inputs. Present findings to the designated "
                "human decision-maker."
            )
        },

        {
            "filename": "hospital_operations_sop_educational.txt",
            "section": "SECTION 6: AI OUTPUT, SOURCE TRACEABILITY, AND HUMAN REVIEW",
            "page": None,
            "content": (
                "AI-generated answers must identify the source "
                "document and page or section when available. "
                "Forecasts and capacity figures must be labelled "
                "with their source, date, units, and assumptions. "
                "A designated human reviewer must validate "
                "information before any operational action."
            )
        }

    ]

    print("\n" + "=" * 60)
    print("HOSPITALOPS AI - RAG GENERATOR")
    print("=" * 60)

    print("\nQUESTION:")
    print(sample_question)

    result = generator.generate_answer(
        sample_question,
        sample_documents
    )

    print("\nAI RESPONSE:")
    print(result["answer"])

    print("\nGENERATION METHOD:")
    print(result["generation_method"])

    print("\nSOURCE REFERENCES:")

    for source in result["sources"]:

        print("Document:", source["filename"])
        print("Section:", source["section"])

    print("\nEducational demonstration.")
    print("Human review required.")
