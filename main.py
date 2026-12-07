from __future__ import annotations
import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "my-business-chatbot")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

DOC_SCOPE = os.getenv("DOC_SCOPE", "public").strip().lower()

PDF_GLOBS = ["*.pdf"]
PUBLIC_HINTS = ("public", "customer", "guide")
PRIVATE_HINTS = ("internal", "management", "confidential")

def missing_env_vars() -> list[str]:
    required = ["GROQ_API_KEY", "PINECONE_API_KEY"]
    return [name for name in required if not os.getenv(name)]

def get_pdf_files() -> list[Path]:
    pdfs: list[Path] = []
    for pattern in PDF_GLOBS:
        pdfs.extend(BASE_DIR.glob(pattern))
    return sorted({path.resolve() for path in pdfs})

def classify_source(path: Path) -> str:
    name = path.name.lower()
    if any(hint in name for hint in PRIVATE_HINTS):
        return "private"
    if any(hint in name for hint in PUBLIC_HINTS):
        return "public"
    return "document"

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

def ensure_index(embedding_dimension: int) -> bool:
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if not pc.has_index(INDEX_NAME):
        pc.create_index(
            name=INDEX_NAME,
            dimension=embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        return False
    return True 

def load_documents() -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=60)
    chunks = []

    for pdf_path in get_pdf_files():
        source = classify_source(pdf_path)
        
        reader = PdfReader(str(pdf_path))
        documents = []
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if not page_text.strip():
                continue
            documents.append(
                Document(
                    page_content=page_text,
                    metadata={"page": page_number, "file_name": pdf_path.name},
                )
            )

        split_documents = splitter.split_documents(documents)

        for chunk in split_documents:
            chunk.metadata.update(
                {
                    "source": source,
                    "file_name": pdf_path.name,
                }
            )

        chunks.extend(split_documents)

    return chunks


@st.cache_resource(show_spinner=False)
def build_vector_store() -> PineconeVectorStore:
    embeddings = get_embeddings()
    dim = len(embeddings.embed_query("dimension probe"))
    index_exists = ensure_index(dim)

    if index_exists:
        return PineconeVectorStore(
            index_name=INDEX_NAME,
            embedding=embeddings,
            pinecone_api_key=os.environ["PINECONE_API_KEY"],
        )
    
    documents = load_documents()
    if not documents:
        raise RuntimeError("No PDF documents found to index.")

    return PineconeVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        index_name=INDEX_NAME,
        pinecone_api_key=os.environ["PINECONE_API_KEY"],
    )


def build_retriever(vector_store: PineconeVectorStore):
    search_kwargs = {"k": 3}
    
    if DOC_SCOPE == "public":
        search_kwargs["filter"] = {"source": "public"}
    elif DOC_SCOPE == "private":
        search_kwargs["filter"] = {"source": "private"}
        
    return vector_store.as_retriever(search_kwargs=search_kwargs)


def answer_question(question: str, retriever, llm: ChatGroq) -> tuple[str, list]:
    documents = retriever.invoke(question)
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
    response = chain.invoke({"question": question, "context": context})
    return response.content, documents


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
        st.write(f"Index: {INDEX_NAME}")
        st.write(f"Groq model: {GROQ_MODEL}")
        st.write(f"Embedding model: {EMBEDDING_MODEL}")
        st.write(f"Document scope: {DOC_SCOPE}")
        st.write(f"PDF files: {len(get_pdf_files())}")

        if st.button("Force Re-index PDFs", use_container_width=True):
            pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
            if pc.has_index(INDEX_NAME):
                pc.delete_index(INDEX_NAME)
            st.cache_resource.clear()
            st.success("Index deleted and cache cleared. Re-indexing...")
            st.rerun()

    try:
        vector_store = build_vector_store()
        retriever = build_retriever(vector_store)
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
                answer, sources = answer_question(user_question, retriever, llm)
                st.markdown(answer)
                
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