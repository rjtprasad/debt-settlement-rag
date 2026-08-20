from typing import List, TypedDict


# ============================================================
# STATE
# ============================================================

class RAGState(TypedDict, total=False):

    question: str

    retrieved_docs: List

    reranked_docs: List

    context: str

    answer: str

    retrieval_relevant: bool

    rag_required: bool

