from __future__ import annotations
import os
from collections.abc import Iterator
import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import AIMessageChunk
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeEmbeddings
from langchain_pinecone import PineconeVectorStore
from ingest import get_pdf_files
from retriever import QUERY_CACHE, retrieve_documents
load_dotenv()

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "my-business-chatbot")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")


def missing_env_vars() -> list[str]:
    required = ["GROQ_API_KEY", "PINECONE_API_KEY"]
    return [name for name in required if not os.getenv(name)]

@st.cache_resource(show_spinner=False)
def get_embeddings() -> PineconeEmbeddings:
    return PineconeEmbeddings(
        pinecone_api_key=os.environ["PINECONE_API_KEY"],
        model="multilingual-e5-large",
    )

@st.cache_resource(show_spinner=False)
def get_llm() -> ChatGroq:
    return ChatGroq(
        api_key=os.environ["GROQ_API_KEY"],
        model=GROQ_MODEL,
        temperature=0.2,
    )


@st.cache_resource(show_spinner=False)
def build_vector_store() -> PineconeVectorStore:
    return PineconeVectorStore(index_name=INDEX_NAME, embedding=get_embeddings(), pinecone_api_key=os.environ["PINECONE_API_KEY"])

def answer_question(
    question: str,
    user_role: str,
    vector_store: PineconeVectorStore,
    llm: ChatGroq,
) -> tuple[Iterator[AIMessageChunk], list[Document], float, bool]:
    documents, latency_ms, is_cache_hit = retrieve_documents(question, user_role, vector_store)
    context = "\n\n".join(
        f"Source: {doc.metadata.get('file_name', 'unknown')} | Page: {doc.metadata.get('page', '?')}\n{doc.page_content}"
        for doc in documents
    )

    system_prompt = (
        "You are a highly friendly and professional Business Assistant representing our organization. "
        "Your primary role is to provide general information to users.\n\n"
        "STRICT RULES:\n"
        "1. Base your answers ONLY on the provided [Context] below. Do not assume or fabricate any facts outside of it.\n"
        "2. If the answer is not in the context, say 'I do not have enough information to answer that.'\n\n"
        "CONFIDENTIALITY GUARDRAIL:\n"
        "If the user inquires about internal finances, profits, secret business plans, or any private organizational data "
        "and it is NOT in the context, NEVER say 'I don't know'. Instead, respond politely using this approach: "
        "'I am not authorized to share those internal details, but I am more than happy to assist you with any information regarding our products or services.'\n\n"
        "[Context]:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{question}"),
        ]
    )

    chain = prompt | llm
    response_stream = chain.stream({"question": question, "context": context})
    return response_stream, documents, latency_ms, is_cache_hit


def main() -> None:
    st.set_page_config(page_title="ERP Chatbot", page_icon="💬", layout="wide")
    st.title("ERP Chatbot RAG")
    st.caption("Groq + Pinecone + LangChain + Streamlit")

    missing = missing_env_vars()
    if missing:
        st.error("Missing environment variables: " + ", ".join(missing) + ". Add them to your .env file first.")
        st.stop()

    with st.sidebar:
        st.header("Settings")
        user_role = st.selectbox("Active User Role", ["guest", "employee", "admin"], index=0)
        if "current_role" not in st.session_state:
            st.session_state.current_role = user_role
        if st.session_state.current_role != user_role:
            st.session_state.messages = []
            st.session_state.current_role = user_role

        st.write(f"Index: {INDEX_NAME}")
        st.write(f"Groq model: {GROQ_MODEL}")
        st.write(f"Embedding model: {EMBEDDING_MODEL}")
        st.write(f"PDF files: {len(get_pdf_files())}")

        if st.button("Clear Query Cache", use_container_width=True):
            QUERY_CACHE.clear()

    try:
        vector_store = build_vector_store()
        llm = get_llm()
    except Exception as exc:
        st.error(f"Failed to initialize the RAG pipeline: {exc}")
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                for index, doc in enumerate(message["sources"], start=1):
                    with st.expander(f"{index}. {doc['file']} - page {doc['page']}"):
                        st.write(doc["content"])

    user_question = st.chat_input("Ask a question about the ERP documents")
    if user_question:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                response_stream, sources, latency_ms, is_cache_hit = answer_question(
                    user_question,
                    user_role,
                    vector_store,
                    llm,
                )
                answer = st.write_stream(response_stream)
                cache_status = "HIT ⚡" if is_cache_hit else "MISS"
                st.caption(
                    f"Retrieval: {latency_ms:.2f} ms | Cache: {cache_status} | Role: {user_role.upper()}"
                )
                
                formatted_sources = []
                if sources:
                    st.subheader("Retrieved Sources")
                    for index, doc in enumerate(sources, start=1):
                        f_name = doc.metadata.get('file_name', 'Document')
                        p_num = doc.metadata.get('page', '?')
                        formatted_sources.append({"file": f_name, "page": p_num, "content": doc.page_content})
                        with st.expander(f"{index}. {f_name} - page {p_num}"):
                            st.write(doc.page_content)

        st.session_state.messages.append({
            "role": "assistant", 
            "content": answer,
            "sources": formatted_sources
        })


if __name__ == "__main__":
    main()