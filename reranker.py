
from langchain_ollama import ChatOllama
import re

class LLMReranker:
    def __init__(self, model="mistral", temperature=0):
        self.llm = ChatOllama(model=model, temperature=temperature)

    def _extract_score(self, text):
        """
        Extrai um número do texto devolvido pelo LLM.
        Normaliza para o intervalo 0–10.
        """
        match = re.search(r"[-+]?\d*\.?\d+", text)
        if not match:
            return 0.0

        score = float(match.group())

        # Normalização: se vier 0–100, converte para 0–10
        if score > 10:
            score = score / 10

        # Limitar ao intervalo 0–10
        return max(0.0, min(score, 10.0))

    def score(self, query, doc_text):
        """
        Avalia a relevância de um documento para a pergunta.
        Devolve um score entre 0 e 10.
        """
        prompt = f"""
Avalia a relevância do texto para responder à pergunta.

Pergunta:
{query}

Texto:
{doc_text}

Instruções:
- Avalia apenas a relevância.
- Ignora qualidade da escrita, tamanho ou detalhes irrelevantes.
- Responde APENAS com um número entre 0 e 10.
"""

        result = self.llm.invoke(prompt).content.strip()
        return self._extract_score(result)

    def rerank(self, query, docs, top_k=3):
        """
        Recebe uma lista de documentos LangChain.
        Devolve os top_k documentos ordenados por relevância.
        """
        scored = []

        for d in docs:
            if not hasattr(d, "page_content"):
                continue

            score = self.score(query, d.page_content)
            scored.append((score, d))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]
