from dotenv import load_dotenv

load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDING_MODEL = "gemini-embedding-2"

LLM_MODEL = "gemini-3.6-flash"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

RETRIEVAL_K = 5
RERANK_TOP_K = 3

# Minimum reranker score considered relevant.
# This should be tuned using evaluation data.
RERANK_THRESHOLD = 0.0

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

DATA_DIR = "data"
FAISS_INDEX_DIR = "faiss_index"
