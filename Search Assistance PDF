import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_community.retrievers import BM25Retriever

DOCUMENTS_FOLDER = "C:/Users/Roberto/Documents/AI Assistance/"
DB_FOLDER = "embeddings/"


def normalize_text(text):
    try:
        return text.encode("latin1").decode("utf-8")
    except:
        return text


# ⚡ Correção + expansão com Mistral (estável)
def process_query(query):
    llm = ChatOllama(model="mistral", temperature=0)

    prompt = f"""
Reformula a pergunta em português de Portugal.

Tarefas:
1. Corrige a pergunta.
2. Reescreve de forma clara.
3. Cria 2 variações semânticas equivalentes.

Pergunta original: {query}

Formato da resposta:
Linha 1: pergunta corrigida
Linha 2: variação 1
Linha 3: variação 2

IMPORTANTE:
- Não uses etiquetas como <linha1>, <linha2>, <linha3>.
- Não uses títulos como "Pergunta corrigida:".
- Responde apenas com as três linhas de texto, sem explicações.
"""

    result = llm.invoke(prompt).content.strip()

    # Separar linhas
    lines = [l.strip() for l in result.split("\n") if l.strip()]

    # Garantir 3 linhas
    while len(lines) < 3:
        lines.append(lines[-1])

    corrected = lines[0]
    v1 = lines[1]
    v2 = lines[2]

    full_query = f"{corrected} | {v1} | {v2}"
    return corrected, full_query


def load_documents():
    ficheiros = os.listdir(DOCUMENTS_FOLDER)
    docs = []

    for file in ficheiros:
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


def load_vector_db():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return Chroma(
        persist_directory=DB_FOLDER,
        embedding_function=embeddings
    )


# 🔥 HÍBRIDO MANUAL (BM25 + Chroma)
def hybrid_search(query, semantic_retriever, bm25):
    sem_docs = semantic_retriever.invoke(query)
    lex_docs = bm25.invoke(query)

    sem_docs = [d for d in sem_docs if hasattr(d, "page_content")]
    lex_docs = [d for d in lex_docs if hasattr(d, "page_content")]

    combined = sem_docs + [d for d in lex_docs if d not in sem_docs]

    return combined[:7]


# 🔥 RERANKING COM LLM (MISTRAL) — devolve (score, doc)
def rerank_documents(query, docs):
    llm = ChatOllama(model="mistral", temperature=0)

    scored = []

    for d in docs:
        if not hasattr(d, "page_content"):
            continue

        prompt = f"""
Pergunta: {query}

Texto do documento:
{d.page_content}

Avalia de 0 a 10 o quão relevante este documento é para responder à pergunta.
Responde apenas com um número.
"""

        score_text = llm.invoke(prompt).content.strip()

        try:
            score = float(score_text)
        except:
            score = 0.0

        scored.append((score, d))

    scored.sort(key=lambda x: x[0], reverse=True)

    return scored[:3]


def create_qa_chain(vectordb, docs):
    print("\n=== DEBUG: A criar cadeia de QA (HÍBRIDA + RERANKING + THRESHOLD) ===")

    semantic_retriever = vectordb.as_retriever(search_kwargs={"k": 5})

    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = 5

    llm = ChatOllama(model="llama3", temperature=0)

    prompt = ChatPromptTemplate.from_template("""
Responde usando APENAS os documentos fornecidos.
Se não encontrares a resposta, diz: "Não encontrei essa informação nos documentos."

Documentos:
{context}

Pergunta:
{input}
""")

    document_chain = create_stuff_documents_chain(llm, prompt)

    THRESHOLD = 4.0  # score mínimo de confiança

    def qa_call(input_dict):
        query = input_dict["input"]

        retrieved = hybrid_search(query, semantic_retriever, bm25)

        scored_docs = rerank_documents(query, retrieved)

        best_score = scored_docs[0][0] if scored_docs else 0.0

        if best_score < THRESHOLD:
            return "Não encontrei essa informação nos documentos."

        top_docs = [doc for score, doc in scored_docs]

        return document_chain.invoke({"context": top_docs, "input": query})

    print("✔ Cadeia de QA híbrida + reranking + threshold criada.")
    return qa_call


def main():
    if not os.path.exists(DB_FOLDER):
        docs = load_documents()
        vectordb = create_vector_db(docs)
    else:
        docs = load_documents()
        vectordb = load_vector_db()

    qa = create_qa_chain(vectordb, docs)

    while True:
        query = input("\nPergunta: ")
        if query.lower() in ["sair", "exit", "quit"]:
            break

        corrected, full_query = process_query(query)

        print("\n=== Pergunta corrigida ===")
        print(corrected)

        print("\n=== Query combinada ===")
        print(full_query)

        result = qa({"input": full_query})

        print("\nResposta:", result)


if __name__ == "__main__":
    main()
