from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from sentence_transformers import CrossEncoder

from rag.config import EMBEDDING_MODEL, LLM_MODEL, RERANKER_MODEL


# ============================================================
# MODELS
# ============================================================

embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL
)

llm = ChatGoogleGenerativeAI(
    model=LLM_MODEL,
)

reranker = CrossEncoder(
    RERANKER_MODEL
)
