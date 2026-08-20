import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR


# ============================================================
# STEP 1
# DOCUMENT INGESTION
# ============================================================

def load_documents():

    documents = []

    pdf_files = [
        os.path.join(DATA_DIR, f)
        for f in os.listdir(DATA_DIR)
        if f.lower().endswith(".pdf")
    ]

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in '{DATA_DIR}/'. "
            "Add at least one .pdf file before running."
        )

    for pdf_file in pdf_files:

        loader = PyPDFLoader(pdf_file)

        docs = loader.load()

        documents.extend(docs)

    return documents


# ============================================================
# STEP 2
# CHUNKING
# ============================================================

def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=CHUNK_SIZE,

        chunk_overlap=CHUNK_OVERLAP,

        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = splitter.split_documents(documents)

    print(f"Number of chunks: {len(chunks)}")

    return chunks
