import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
QDRANT_PATH = os.getenv("QDRANT_PATH", "./qdrant_db")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "learning_vectors")

# 👇 Change this to the actual path/name of your PDF file
PDF_PATH = "D:\Employee Data Protection & Confidentiality Agreement (1).docx.pdf"

if not API_KEY:
    raise ValueError("GEMINI_API_KEY missing in .env")

if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"PDF not found at: {PDF_PATH}")

print("1. Loading PDF...")
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

print("2. Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(docs)

print("3. Creating embeddings and saving to local Qdrant...")
embedding_model = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=API_KEY
)

QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    path=QDRANT_PATH,
    collection_name=COLLECTION_NAME
)

print(f"✅ Done! Indexed {len(chunks)} chunks into '{COLLECTION_NAME}' at '{QDRANT_PATH}'.")