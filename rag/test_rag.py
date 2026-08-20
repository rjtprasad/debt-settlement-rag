import os
import shutil
import pytest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

# Patch models before importing other modules that import rag.models
@pytest.fixture(autouse=True)
def mock_models():
    with patch("langchain_google_genai.GoogleGenerativeAIEmbeddings") as mock_embeddings, \
         patch("langchain_google_genai.ChatGoogleGenerativeAI") as mock_llm, \
         patch("sentence_transformers.CrossEncoder") as mock_reranker:
        
        # Setup mock embeddings
        mock_emb_instance = MagicMock()
        # Return a list of embeddings with length matching the input list of texts
        mock_emb_instance.embed_documents.side_effect = lambda texts: [[0.1] * 768] * len(texts)
        mock_emb_instance.embed_query.return_value = [0.1] * 768
        # If called as a function (which LangChain FAISS may do due to MagicMock being callable), return the embedding directly
        mock_emb_instance.return_value = [0.1] * 768
        mock_embeddings.return_value = mock_emb_instance
        
        # Setup mock LLM
        mock_llm_instance = MagicMock()
        mock_llm_instance.invoke.return_value = AIMessage(content="Mocked answer response")
        mock_llm.return_value = mock_llm_instance
        
        # Setup mock reranker
        mock_reranker_instance = MagicMock()
        mock_reranker_instance.predict.return_value = [0.9] # High score
        mock_reranker.return_value = mock_reranker_instance
        
        yield {
            "embeddings": mock_emb_instance,
            "llm": mock_llm_instance,
            "reranker": mock_reranker_instance
        }


def test_chunking():
    from rag.ingestion import create_chunks
    
    docs = [
        Document(page_content="This is page 1", metadata={"source": "test.pdf", "page": 1}),
        Document(page_content="This is page 2", metadata={"source": "test.pdf", "page": 2})
    ]
    
    chunks = create_chunks(docs)
    assert len(chunks) >= 2
    assert chunks[0].page_content == "This is page 1"


def test_vector_store(tmp_path, mock_models):
    from rag.vector_store import create_vector_database
    
    chunks = [
        Document(page_content="Chunk content 1", metadata={"source": "test.pdf", "page": 1}),
        Document(page_content="Chunk content 2", metadata={"source": "test.pdf", "page": 2})
    ]
    
    # Temporarily patch FAISS_INDEX_DIR in rag.config to a temp path
    test_index_dir = str(tmp_path / "test_faiss_index")
    
    with patch("rag.vector_store.FAISS_INDEX_DIR", test_index_dir):
        db = create_vector_database(chunks)
        assert db is not None
        assert os.path.exists(test_index_dir)


def test_relevance_routing():
    from rag.state import RAGState
    from rag.nodes import check_relevance, route_after_relevance_check
    
    # Case 1: High relevance score
    state_relevant = RAGState(
        question="What is the policy?",
        retrieved_docs=[],
        reranked_docs=[(Document(page_content="doc"), 0.9)],
        context="",
        answer="",
        retrieval_relevant=False
    )
    res = check_relevance(state_relevant)
    assert res["retrieval_relevant"] is True
    
    state_route_relevant = state_relevant.copy()
    state_route_relevant["retrieval_relevant"] = True
    assert route_after_relevance_check(state_route_relevant) == "build_context"
    
    # Case 2: Low relevance score
    state_irrelevant = RAGState(
        question="What is the policy?",
        retrieved_docs=[],
        reranked_docs=[(Document(page_content="doc"), -1.0)],
        context="",
        answer="",
        retrieval_relevant=False
    )
    res_irr = check_relevance(state_irrelevant)
    assert res_irr["retrieval_relevant"] is False
    
    state_route_irrelevant = state_irrelevant.copy()
    state_route_irrelevant["retrieval_relevant"] = False
    assert route_after_relevance_check(state_route_irrelevant) == "fallback"


def test_graph_integration(tmp_path, mock_models):
    # Create temporary FAISS index dir path to avoid writing to production index
    temp_faiss_dir = tmp_path / "faiss_index"
    
    # We patch FAISS_INDEX_DIR and load_documents in vector_store so the graph builds cleanly
    with patch("rag.vector_store.FAISS_INDEX_DIR", str(temp_faiss_dir)), \
         patch("rag.vector_store.load_documents") as mock_load:
         
        # Mock document loader to return standard test documents
        mock_load.return_value = [
            Document(page_content="Standard policy details about loan repayment.", metadata={"source": "loan.pdf", "page": 1})
        ]
        
        # Build database and patch it into nodes
        from rag.vector_store import load_or_build_vector_database
        import rag.nodes
        
        db = load_or_build_vector_database()
        
        with patch("rag.nodes.vector_db", db):
            from rag.graph import ask_question
            
            with patch("rag.nodes.llm", mock_models["llm"]):
                # Run pipeline (RAG routing mocked to True)
                with patch("rag.nodes.classify_query", return_value={"rag_required": True}):
                    answer = ask_question("What is the repayment policy?")
                    assert answer == "Mocked answer response"

                # Run pipeline (RAG routing mocked to False)
                with patch("rag.nodes.classify_query", return_value={"rag_required": False}):
                    answer = ask_question("Hello, who are you?")
                    assert answer == "Mocked answer response"


def test_classification_and_routing(mock_models):
    from rag.state import RAGState
    from rag.nodes import classify_query, route_after_classification, direct_answer
    
    with patch("rag.nodes.llm", mock_models["llm"]):
        # Test case 1: Classifier returns "RAG"
        mock_models["llm"].invoke.return_value = AIMessage(content="RAG")
        state = RAGState(question="What is the interest rate?")
        res = classify_query(state)
        assert res["rag_required"] is True
        
        state["rag_required"] = res["rag_required"]
        assert route_after_classification(state) == "retrieve"
        
        # Test case 2: Classifier returns "GENERAL"
        mock_models["llm"].invoke.return_value = AIMessage(content="GENERAL")
        state = RAGState(question="Hello, who are you?")
        res = classify_query(state)
        assert res["rag_required"] is False
        
        state["rag_required"] = res["rag_required"]
        assert route_after_classification(state) == "direct_answer"

        # Test direct answer node
        mock_models["llm"].invoke.return_value = AIMessage(content="I am a helpful assistant.")
        ans_res = direct_answer(state)
        assert ans_res["answer"] == "I am a helpful assistant."

