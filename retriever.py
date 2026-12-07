from flashrank import Ranker, RerankRequest
import time
from langchain_core.documents import Document
from langchain_pinecone import PineconeVectorStore

ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
QUERY_CACHE: dict[str, list[Document]] = {}

def retrieve_documents(
        question: str,
        user_role: str,
        vector_store: PineconeVectorStore,
        top_k: int = 15,
        top_n: int = 4,
) -> tuple[list[Document], float, bool]:
    """
    Retrieve documents from the vector store based on the question and user role.

    Args:
        question (str): The question to retrieve documents for.
        user_role (str): The role of the user making the request.
        vector_store (PineconeVectorStore): The vector store to retrieve documents from.
        top_k (int, optional): The number of top documents to retrieve. Defaults to 15.
        top_n (int, optional): The number of top documents to return after reranking. Defaults to 4.
        Returns:
        tuple[list[Document], float, bool]: A tuple containing the retrieved documents, the time taken for the retrieval, and a boolean indicating if the documents were cached.
    """

    start_time = time.perf_counter()
    cache_key = f"{user_role.lower()}:{question.strip().lower()}"

    if cache_key in QUERY_CACHE:
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return QUERY_CACHE[cache_key], elapsed_ms, True   

    candidates = vector_store.similarity_search(
        query=question,
        k=top_k,
        filter={"allowed_roles": {"$in": [user_role.lower()]}}
    )

    if not candidates:
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return [], elapsed_ms, False

    passages = [{"id":i, "text": doc.page_content} for i, doc in enumerate(candidates)]
    rerank_request = RerankRequest(query=question, passages=passages)
    reranked_results = ranker.rerank(rerank_request)

    reranked_docs = [candidates[result["id"]] for result in reranked_results[:top_n]]
    QUERY_CACHE[cache_key] = reranked_docs
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    return reranked_docs, elapsed_ms, False
