import os

from langchain_community.vectorstores import FAISS

from rag.config import FAISS_INDEX_DIR
from rag.ingestion import create_chunks, load_documents
from rag.models import embeddings


# ============================================================
# STEP 3
# EMBEDDINGS + FAISS
# ============================================================

def create_vector_database(chunks):

    vector_db = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # Save FAISS index locally
    vector_db.save_local(FAISS_INDEX_DIR)

    return vector_db


def load_or_build_vector_database():

    if os.path.exists(FAISS_INDEX_DIR):

        print("Loading existing FAISS index from disk...")

        return FAISS.load_local(
            FAISS_INDEX_DIR,
            embeddings,
            allow_dangerous_deserialization=True
        )

    print("Building FAISS index from documents in data/...")

    documents = load_documents()

    chunks = create_chunks(documents)

    return create_vector_database(chunks)
