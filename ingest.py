import time
import pymupdf
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeEmbeddings, PineconeVectorStore

BASE_DIR = Path(__file__).resolve().parent
PDF_GLOBS = ["*.pdf"]
PUBLIC_HINTS = ("public", "customer", "guide")
PRIVATE_HINTS = ("management", "confidential")
INTERNAL_HINTS = ("internal", "staff", "hr")

def classify_source(path: Path) -> tuple[str, list[str]]:
    name = path.name.lower()
    if any(hint in name for hint in PRIVATE_HINTS):
        return "confidential", ["admin"]
    if any(hint in name for hint in INTERNAL_HINTS):
        return "intranet", ["employee","admin"]
    return "public", ["guest", "employee", "admin"]

def get_pdf_files() -> list[Path]:
    pdfs: list[Path] = []
    for pattern in PDF_GLOBS:
        pdfs.extend(BASE_DIR.glob(pattern))
    return sorted({path.resolve() for path in pdfs})

def is_already_index(pc_index, file_hash, dimension: int) -> bool:
    query_result = pc_index.query(
        vector=[0.0] * dimension,
        filter={"hash": {"$eq": file_hash}},
        top_k=1
    )
    return len(query_result.matches) > 0

def load_documents(pc_index, dimension: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=60)
    chunks = []

    for pdf_path in get_pdf_files():
        access_level, allowed_roles = classify_source(pdf_path)
        hash_doc = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        if is_already_index(pc_index, hash_doc, dimension):
            print(f"Skipping {pdf_path.name} as it is already indexed.")
            continue

        start_time = time.perf_counter()

        with pymupdf.open(str(pdf_path)) as doc:
            print(f"Processing {pdf_path.name}...")

            documents = []
            for page_number, page in enumerate(doc, start=1):
                page_text = page.get_text("text") or ""
                if not page_text.strip():
                    continue
                documents.append(
                    Document(
                        page_content=page_text,
                        metadata={
                            "page": page_number, 
                            "file_name": pdf_path.name,
                            "access_level": access_level,
                            "allowed_roles": allowed_roles,
                            "hash": hash_doc
                            },
                    )
                )

        split_documents = splitter.split_documents(documents)
        chunks.extend(split_documents)

        elapsed_time = (time.perf_counter() - start_time) * 1000
        print(f"Split {len(documents)} pages into {len(split_documents)} chunks in {elapsed_time:.2f} ms.")

        

    return chunks

def index_documents(chunks, vector_store, batch_size=100):
    if not chunks:
        print("No new documents to index.")
        return
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        vector_store.add_documents(batch)
        print(f"Indexed {len(batch)} documents. Total indexed: {i + len(batch)} / {len(chunks)}")

if __name__ == "__main__":
    load_dotenv()
    INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "my-business-chatbot")
    embeddings = PineconeEmbeddings(
        pinecone_api_key = os.environ["PINECONE_API_KEY"],
        model = "multilingual-e5-large"
    )
    dimension = len(embeddings.embed_query("dimension probe"))
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if not pc.has_index(INDEX_NAME):
        pc.create_index(
            name=INDEX_NAME,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=os.environ.get("PINECONE_CLOUD", "aws"), region=os.environ.get("PINECONE_REGION", "us-east-1")),
        )

    vector_store = PineconeVectorStore(
            index_name=INDEX_NAME,
            embedding=embeddings,
            pinecone_api_key=os.environ["PINECONE_API_KEY"],
        )
    
    pc_index = pc.Index(INDEX_NAME)
    chunks = load_documents(pc_index, dimension)
    index_documents(chunks, vector_store)