import re


class AnswerValidator:

    def __init__(self, minimum_overlap=0.35):

        self.minimum_overlap = minimum_overlap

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
            "based", "following", "according", "also"
        }

    def tokenize(self, text):

        words = re.findall(
            r"\b[a-zA-Z]+\b",
            text.lower()
        )

        return {
            word for word in words
            if word not in self.stopwords
            and len(word) > 2
        }

    def validate_sentence(self, sentence, source_text):

        sentence_words = self.tokenize(sentence)
        source_words = self.tokenize(source_text)

        if not sentence_words:
            return True, 1.0

        overlap = sentence_words.intersection(source_words)

        score = len(overlap) / len(sentence_words)

        return score >= self.minimum_overlap, score

    def validate_answer(self, answer, retrieved_documents):

        if not answer or not retrieved_documents:

            return {
                "is_valid": False,
                "unsupported_sentences": [],
                "validation_scores": []
            }

        source_text = " ".join(
            document.get("content", "")
            for document in retrieved_documents
        )

        # Split generated answer into sentences.
        sentences = re.split(
            r"(?<=[.!?])\s+|\n+",
            answer
        )

        unsupported_sentences = []
        validation_scores = []

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            # Ignore markdown headings and numbering.
            cleaned_sentence = re.sub(
                r"^[#*\-\d.\s]+",
                "",
                sentence
            ).strip()

            if not cleaned_sentence:
                continue

            is_supported, score = self.validate_sentence(
                cleaned_sentence,
                source_text
            )

            validation_scores.append({
                "sentence": cleaned_sentence,
                "score": round(score, 3),
                "supported": is_supported
            })

            if not is_supported:
                unsupported_sentences.append(
                    cleaned_sentence
                )

        return {
            "is_valid": len(unsupported_sentences) == 0,
            "unsupported_sentences": unsupported_sentences,
            "validation_scores": validation_scores
        }


if __name__ == "__main__":

    validator = AnswerValidator()

    source = [
        {
            "content": (
                "Review forecast OPD visits, admissions, "
                "and laboratory workload. Obtain current "
                "staffing availability from an authorized "
                "roster. Refer possible staffing gaps to "
                "the authorized staffing manager."
            )
        }
    ]

    answer = (
        "Review forecast OPD visits, admissions, "
        "and laboratory workload. "
        "Staff scheduling must be approved by the "
        "national healthcare authority."
    )

    result = validator.validate_answer(
        answer,
        source
    )

    print("\nHOSPITALOPS AI - ANSWER VALIDATION")
    print("=" * 55)

    print("VALID:", result["is_valid"])

    print("\nVALIDATION DETAILS:")

    for item in result["validation_scores"]:

        print("\nSentence:", item["sentence"])
        print("Overlap:", item["score"])
        print("Supported:", item["supported"])

    print("\nUNSUPPORTED SENTENCES:")

    for sentence in result["unsupported_sentences"]:
        print("-", sentence)