from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP, SEPARATORS
from vector_store import build_vector_store

text_splitter = RecursiveCharacterTextSplitter(
  chunk_size=CHUNK_SIZE,
  chunk_overlap=CHUNK_OVERLAP,
  separators=SEPARATORS
)

def split_documents(loader):
  chunks = text_splitter.split_documents(loader.load())
  vector_db = build_vector_store()
  vector_db.add_documents(chunks)
  print(f"Ingested {len(chunks)} chunks from {loader}")
  return chunks