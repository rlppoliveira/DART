import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_community.retrievers import BM25Retriever  # Lexical search retriever

# PRO reranker module
from reranking.reranker import LLMReranker

# Context compression PRO
from processing.context_compressor import ContextCompressor


# Paths for documents and vector database
DOCUMENTS_FOLDER = "C:/Users/Roberto/Documents/AI Assistance/"
DB_FOLDER = "embeddings/"


# Normalize text to avoid encoding issues from PDFs/DOCX
def normalize_text(text):
    try:
        return text.encode("latin1").decode("utf-8")
    except:
        return text


# Query correction + semantic expansion using Mistral
def process_query(query):
    llm = ChatOllama(model="mistral", temperature=0)

    prompt = f"""
Rewrite the question in European Portuguese.

Tasks:
1. Correct the question.
2. Rewrite it clearly.
3. Create 2 semantically equivalent variations.

Original question: {query}

Response format:
Line 1: corrected question
Line 2: variation 1
Line 3: variation 2

IMPORTANT:
- Do NOT use labels or titles.
- Respond ONLY with the three lines.
"""

    result = llm.invoke(prompt).content.strip()

    lines = [l.strip() for l in result.split("\n") if l.strip()]

    while len(lines) < 3:
        lines.append(lines[-1])

    corrected = lines[0]
    v1 = lines[1]
    v2 = lines[2]

    full_query = f"{corrected} | {v1} | {v2}"
    return corrected, full_query


# Load all documents from the folder
def load_documents():
    files = os.listdir(DOCUMENTS_FOLDER)
    docs = []

    for file in files:
        path = os.path.join(DOCUMENTS_FOLDER, file)

        if file.endswith(".pdf"):
            loader = PyPDFLoader(path)
        elif file.endswith(".docx"):
            loader = Docx2txtLoader(path)
        elif file.endswith(".txt"):
            loader = TextLoader(path, encoding="utf-8")
        else:
            continue

        loaded = loader.load()
        for d in loaded:
            d.page_content = normalize_text(d.page_content)

        docs.extend(loaded)

    return docs


# Create vector database (Chroma)
def create_vector_db(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=30
    )

    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    vectordb = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=DB_FOLDER
    )

    return vectordb


# Load existing vector database
def load_vector_db():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return Chroma(
        persist_directory=DB_FOLDER,
        embedding_function=embeddings
    )


# Hybrid retrieval (semantic + lexical)
def hybrid_search(query, semantic_retriever, bm25):
    sem_docs = semantic_retriever.invoke(query)
    lex_docs = bm25.invoke(query)

    sem_docs = [d for d in sem_docs if hasattr(d, "page_content")]
    lex_docs = [d for d in lex_docs if hasattr(d, "page_content")]

    combined = sem_docs + [d for d in lex_docs if d not in sem_docs]

    return combined[:7]


# Dynamic Threshold PRO
def dynamic_threshold(scores):
    """
    Adaptive confidence check based on score distribution.
    Returns True if the system should trust the top score.
    """

    if not scores:
        return False

    best = scores[0]
    second = scores[1] if len(scores) > 1 else 0
    mean_score = sum(scores) / len(scores)
    gap = best - second

    # Rule 1: absolute minimum
    if best < 3.0:
        return False

    # Rule 2: confidence gap too small
    if gap < 0.5:
        return False

    # Rule 3: best score not significantly above average
    if best < mean_score + 0.5:
        return False

    return True


# Build the full QA pipeline
def create_qa_chain(vectordb, docs):
    print("\n=== DEBUG: Creating QA chain (HYBRID + RERANKING PRO + DYNAMIC THRESHOLD + CONTEXT COMPRESSION) ===")

    semantic_retriever = vectordb.as_retriever(search_kwargs={"k": 5})

    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = 5

    llm = ChatOllama(model="llama3", temperature=0)

    reranker = LLMReranker(model="mistral", temperature=0)

    compressor = ContextCompressor(model="mistral", temperature=0)

    prompt = ChatPromptTemplate.from_template("""
Answer ONLY using the provided documents.
If the answer is not found, say: "I did not find that information in the documents."

Documents:
{context}

Question:
{input}
""")

    document_chain = create_stuff_documents_chain(llm, prompt)

    def qa_call(input_dict):
        query = input_dict["input"]

        retrieved = hybrid_search(query, semantic_retriever, bm25)
        if not retrieved:
            return "I did not find that information in the documents."

        scored_docs = reranker.rerank(query, retrieved, top_k=3)
        if not scored_docs:
            return "I did not find that information in the documents."

        scores = [score for score, doc in scored_docs]

        if not dynamic_threshold(scores):
            return "I did not find that information in the documents."

        # Context Compression PRO
        compressed_docs = []
        for score, doc in scored_docs:
            compressed_text = compressor.compress(query, doc.page_content)
            doc.page_content = compressed_text
            compressed_docs.append(doc)

        return document_chain.invoke({"context": compressed_docs, "input": query})

    print("✔ QA chain with Hybrid Retrieval + Reranking PRO + Dynamic Threshold + Context Compression created.")
    return qa_call


# Main program loop
def main():
    if not os.path.exists(DB_FOLDER):
        docs = load_documents()
        vectordb = create_vector_db(docs)
    else:
        docs = load_documents()
        vectordb = load_vector_db()

    qa = create_qa_chain(vectordb, docs)

    while True:
        query = input("\nQuestion: ")
        if query.lower() in ["exit", "quit"]:
            break

        corrected, full_query = process_query(query)

        print("\n=== Corrected question ===")
        print(corrected)

        print("\n=== Combined query ===")
        print(full_query)

        result = qa({"input": full_query})

        print("\nAnswer:", result)


if __name__ == "__main__":
    main()
