from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from config import LLM_MODEL, OPENAI_API_KEY

SYSTEM_PROMPT = (
  "You are an FAQ assistant. Answer the user's question using ONLY the context "
  "below. If the context does not contain enough information to answer, say "
  "you don't have that information — never make up an answer.\n\n"
  "Context:\n{context}"
)

prompt = ChatPromptTemplate.from_messages([
  ("system", SYSTEM_PROMPT),
  ("human", "{question}"),
])


def chatbot_model():
  return ChatOpenAI(
    openai_api_key=OPENAI_API_KEY,
    model_name=LLM_MODEL,
    temperature=0,
    max_retries=2,
  )


def format_context(retrieved_docs):
  return "\n\n".join(doc.page_content for doc in retrieved_docs)


def generate_answer(question, retrieved_docs):
  chain = prompt | chatbot_model() | StrOutputParser()
  return chain.invoke({
    "context": format_context(retrieved_docs),
    "question": question,
  })
