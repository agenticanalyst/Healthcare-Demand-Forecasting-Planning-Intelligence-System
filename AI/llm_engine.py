import ollama


class HospitalOpsAI:

    def __init__(self, model="llama3.2:1b"):
        self.model = model

    def generate_response(self, prompt):

        response = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """
                    You are HospitalOps AI.

                    You assist hospital administrators with:
                    - Demand forecasting
                    - Bed capacity planning
                    - Staff scheduling
                    - Laboratory operations

                    Analyze only the information provided.
                    Never invent hospital data.
                    Clearly mention assumptions.
                    Never make clinical decisions.
                    """
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response["message"]["content"]


if __name__ == "__main__":

    ai = HospitalOpsAI()

    result = ai.generate_response(
        "Explain how hospital bed demand forecasting "
        "can improve operational planning."
    )

    print("\nHOSPITALOPS AI RESPONSE\n")
    print(result)