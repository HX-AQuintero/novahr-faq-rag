from langchain_chroma import Chroma

from config import COLLECTION_NAME, CHROMA_PERSIST_DIR
from embeddings import get_embeddings_model

def build_vector_store():
  vector_db = Chroma(collection_name=COLLECTION_NAME,
                     embedding_function=get_embeddings_model(),
                     persist_directory=CHROMA_PERSIST_DIR)
  return vector_db