"""rag_chain.py

Build a Retrieval-Augmented Generation (RAG) pipeline using:
 - ChromaDB (persisted local vectorstore)
 - A retriever (k=4)
 - A strict prompt template that forces answers to come ONLY from retrieved context
 - Google Gemini via LangChain's ChatGoogleGenerativeAI (model: gemini-pro)

The module exposes `rag_chain(query: str) -> str` which returns the model's
answer string for the provided query.

Notes:
 - Do NOT store API keys here. Google authentication should be configured in
   the environment (e.g. GOOGLE_APPLICATION_CREDENTIALS).
 - This file focuses on clarity and exam-friendly comments explaining each
   step (retriever, prompt, chain, and why Gemini is chosen).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from langchain.embeddings import VertexAIEmbeddings
from langchain.chat_models import ChatGoogleGenerativeAI
from langchain.vectorstores import Chroma
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA


# Configurable defaults
PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "products"
# Number of top similar chunks to retrieve. 3-4 is a common sweet spot: enough
# context for the model, but not so much that the prompt becomes noisy.
RETRIEVER_K = 4


def load_vectorstore(persist_directory: str = PERSIST_DIR, collection_name: Optional[str] = COLLECTION_NAME) -> Chroma:
    """Load the persisted Chroma vectorstore.

    We re-create the embeddings object here (VertexAIEmbeddings) so that
    Chroma can perform similarity comparisons consistently. The persisted DB
    contains vectors; providing the same embedding function ensures LangChain
    can rehydrate and query the collection.
    """

    persist_path = Path(persist_directory)
    if not persist_path.exists():
        raise FileNotFoundError(f"Chroma persist directory not found: {persist_path.resolve()}")

    # Initialize the embedding function compatible with how data was ingested.
    embeddings = VertexAIEmbeddings()

    # Load the Chroma vectorstore from disk. We pass the embedding function so
    # vector distance computations and any re-embedding behaviour remain
    # consistent with ingestion time.
    vectordb = Chroma(persist_directory=str(persist_path), collection_name=collection_name, embedding_function=embeddings)
    return vectordb


def build_retriever(vectordb: Chroma, k: int = RETRIEVER_K):
    """Create and return a retriever configured for top-k retrieval.

    The retriever wraps the vectorstore and provides a simple interface for
    fetching the most similar document chunks to a query. We supply `k` so
    the chain receives a bounded number of context chunks.
    """

    # as_retriever returns a Retriever object that the LangChain chains know
    # how to interact with. search_kwargs controls how many items are returned.
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    return retriever


def build_prompt_template() -> PromptTemplate:
    """Create a prompt template that injects retrieved context and the user question.

    Key design decisions documented:
    - The template explicitly instructs the model to answer ONLY from the
      provided context. This reduces hallucinations by limiting the model's
      knowledge source.
    - If the answer cannot be found in the context, the model is instructed
      to respond with a short admission (e.g., "I don't know based on the provided context.").
    - The template includes markers (like 'Context:' and 'Question:') to
      clearly separate parts of the input; this helps the model parse the
      input structure reliably.
    """

    template = (
        "You are an assistant that answers questions using ONLY the information "
        "provided in the 'Context' below. Do NOT use outside knowledge. If the "
        "answer is not contained in the context, respond: 'I don't know based on the provided context.'\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer concisely and only using the context above. Cite the relevant "
        "context when possible."
    )

    return PromptTemplate(input_variables=["context", "question"], template=template)


def build_chain(retriever, model_name: str = "gemini-pro") -> RetrievalQA:
    """Construct the RAG chain using a Google Gemini chat model.

    Why Gemini (gemini-pro):
    - Gemini models (via Google) are state-of-the-art for many tasks and
      provide strong instruction-following and context utilization.
    - gemini-pro is chosen here to prioritize quality for answers in an
      exam/assessment setting; in production you may choose a different
      model variant depending on cost and latency requirements.
    """

    # Initialize the chat model for generation. Authentication must be set up
    # in the environment (e.g. GOOGLE_APPLICATION_CREDENTIALS pointing to a
    # service account JSON that has access to Vertex/Generative APIs).
    llm = ChatGoogleGenerativeAI(model=model_name)

    # Prompt that will be used to inject the retrieved documents + question.
    prompt = build_prompt_template()

    # RetrievalQA wires together: retriever -> prompt -> LLM. We use chain_type
    # 'stuff' which stuffs the retrieved docs into the prompt template.
    # The chain will (a) call retriever to get docs and (b) pass them into the
    # prompt for the LLM to generate a grounded answer.
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
    )

    return qa_chain


def rag_chain(query: str) -> str:
    """Top-level function: run the full RAG pipeline and return the answer.

    Steps:
    1. Load the persisted ChromaDB vectorstore.
    2. Create a retriever (k=RETRIEVER_K).
    3. Build the RAG chain with Gemini and a strict prompt.
    4. Run the chain with the provided query and return the response text.

    Returns:
        The string response from the RAG chain.
    """

    # 1) Load vectorstore
    vectordb = load_vectorstore()

    # 2) Create retriever configured to return top-k relevant chunks
    retriever = build_retriever(vectordb, k=RETRIEVER_K)

    # 3) Build chain (Gemini)
    qa_chain = build_chain(retriever, model_name="gemini-pro")

    # 4) Execute the chain. `run` returns the final generated answer text.
    answer = qa_chain.run(query)
    return answer


if __name__ == "__main__":
    # Quick manual test (won't run a real Gemini call unless credentials are set)
    sample_question = "What is the warranty for the SmartWatch Pro X?"
    print("Query:", sample_question)
    try:
        resp = rag_chain(sample_question)
        print("Answer:\n", resp)
    except Exception as e:
        print("Failed to run rag_chain locally. Ensure Chroma DB exists and "
              "Google credentials are configured. Error:", e)
