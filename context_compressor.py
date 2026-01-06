from langchain_ollama import ChatOllama

class ContextCompressor:
    def __init__(self, model="mistral", temperature=0):
        self.llm = ChatOllama(model=model, temperature=temperature)

    def compress(self, query, text):
        """
        Extracts only the parts of the document that help answer the question.
        Removes irrelevant content and keeps only meaningful sentences.
        """

        prompt = f"""
You are a context compression assistant.

Your task:
- Read the document.
- Extract ONLY the sentences that help answer the question.
- Remove everything irrelevant.
- Keep the meaning intact.
- Respond ONLY with the compressed text.

Question:
{query}

Document:
{text}

Compressed text:
"""

        result = self.llm.invoke(prompt).content.strip()

        # If compression fails or returns empty, fallback to original
        return result if len(result) > 10 else text
