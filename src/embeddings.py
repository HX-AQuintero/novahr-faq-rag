from langchain_openai import OpenAIEmbeddings

from config import OPENAI_API_KEY

def get_embeddings_model():
  embeddings_model = OpenAIEmbeddings(
    openai_api_key=OPENAI_API_KEY,
    model="text-embedding-3-small"
  )
  return embeddings_model