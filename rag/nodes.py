from rag.config import RERANK_THRESHOLD, RERANK_TOP_K, RETRIEVAL_K
from rag.models import llm, reranker
from rag.state import RAGState
from rag.vector_store import load_or_build_vector_database


# ============================================================
# BUILD VECTOR DATABASE
# ============================================================

vector_db = load_or_build_vector_database()


# ============================================================
# STEP 4
# RETRIEVAL
# ============================================================

def retrieve_documents(state: RAGState):

    question = state["question"]

    # Dense retrieval
    #
    # FAISS retrieves the top 5 chunks
    # based on embedding similarity.

    docs = vector_db.similarity_search(
        question,
        k=RETRIEVAL_K
    )

    print("\nRetrieved documents:")

    for i, doc in enumerate(docs):

        print(
            f"\n--- Document {i + 1} ---"
        )

        print(doc.page_content[:300])

    return {
        "retrieved_docs": docs
    }


# ============================================================
# STEP 5
# RE-RANKING
# ============================================================

def rerank_documents(state: RAGState):

    question = state["question"]

    documents = state["retrieved_docs"]

    # Create query-document pairs

    pairs = [
        (
            question,
            document.page_content
        )
        for document in documents
    ]

    # Cross encoder calculates
    # relevance score for each pair.

    scores = reranker.predict(pairs)

    scored_documents = list(
        zip(documents, scores)
    )

    # Sort highest score first

    scored_documents.sort(
        key=lambda x: x[1],
        reverse=True
    )

    # Keep top 3

    top_documents = scored_documents[
        :RERANK_TOP_K
    ]

    print("\nReranking results:")

    for doc, score in top_documents:

        print(
            f"Score: {score:.4f}"
        )

        print(
            doc.page_content[:200]
        )

    return {
        "reranked_docs": top_documents
    }


# ============================================================
# STEP 6
# CHECK RETRIEVAL QUALITY
# ============================================================

def check_relevance(state: RAGState):

    reranked_docs = state["reranked_docs"]

    if not reranked_docs:

        return {
            "retrieval_relevant": False
        }

    # Highest reranking score

    best_score = reranked_docs[0][1]

    print(
        f"\nBest relevance score: {best_score}"
    )

    if best_score >= RERANK_THRESHOLD:

        return {
            "retrieval_relevant": True
        }

    return {
        "retrieval_relevant": False
    }


# ============================================================
# STEP 7
# BUILD CONTEXT
# ============================================================

def build_context(state: RAGState):

    reranked_docs = state["reranked_docs"]

    context_parts = []

    for index, (doc, score) in enumerate(
        reranked_docs
    ):

        source = doc.metadata.get(
            "source",
            "unknown"
        )

        page = doc.metadata.get(
            "page",
            "unknown"
        )

        context_parts.append(

            f"""
SOURCE {index + 1}

Document: {source}
Page: {page}

Content:
{doc.page_content}
"""
        )

    context = "\n\n".join(
        context_parts
    )

    return {
        "context": context
    }


# ============================================================
# STEP 8
# GENERATE FINAL ANSWER
# ============================================================

def generate_answer(state: RAGState):

    question = state["question"]

    context = state["context"]

    prompt = f"""
You are a helpful RAG assistant.

Answer the user's question ONLY using
the provided context.

If the answer is not present in the context,
say:

"I don't have enough information in the
provided documents to answer this."

Do not invent information.

-----------------------
CONTEXT
-----------------------

{context}

-----------------------
QUESTION
-----------------------

{question}

-----------------------
ANSWER
-----------------------
"""

    response = llm.invoke(prompt)

    content = response.content
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and "text" in part:
                text_parts.append(part["text"])
            elif isinstance(part, str):
                text_parts.append(part)
        content = "".join(text_parts)

    return {
        "answer": content
    }


# ============================================================
# STEP 9
# FALLBACK
# ============================================================

def fallback_answer(state: RAGState):

    return {
        "answer": (
            "I don't have enough information "
            "in the provided documents to answer "
            "this question."
        )
    }


# ============================================================
# CONDITIONAL ROUTING
# ============================================================

def route_after_relevance_check(state: RAGState):

    if state["retrieval_relevant"]:

        return "build_context"

    return "fallback"


# ============================================================
# CLASSIFY QUERY
# ============================================================

def classify_query(state: RAGState):

    question = state["question"]

    prompt = f"""
You are an intelligent query router.
Analyze the user's question and decide if it requires domain-specific document retrieval (e.g., about loan policies, guidelines, interest rates, rules) or if it can be answered using general knowledge.

User Question: {question}

Respond with exactly one word: "RAG" if it requires searching internal documents, or "GENERAL" if it can be answered directly using general knowledge. Do not include any other text.
"""
    response = llm.invoke(prompt)

    content = response.content
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and "text" in part:
                text_parts.append(part["text"])
            elif isinstance(part, str):
                text_parts.append(part)
        content = "".join(text_parts)

    decision = content.strip().upper()

    print(f"\nQuery classification decision: {decision}")

    return {
        "rag_required": "RAG" in decision
    }


# ============================================================
# DIRECT ANSWER
# ============================================================

def direct_answer(state: RAGState):

    question = state["question"]

    prompt = f"""
You are a helpful assistant.
Answer the user's question directly and concisely.

Question: {question}

Answer:
"""
    response = llm.invoke(prompt)

    content = response.content
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and "text" in part:
                text_parts.append(part["text"])
            elif isinstance(part, str):
                text_parts.append(part)
        content = "".join(text_parts)

    return {
        "answer": content
    }


# ============================================================
# ROUTE AFTER CLASSIFICATION
# ============================================================

def route_after_classification(state: RAGState):

    if state.get("rag_required", True):

        return "retrieve"

    return "direct_answer"

