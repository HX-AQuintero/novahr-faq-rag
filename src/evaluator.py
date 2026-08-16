from langchain_core.prompts import ChatPromptTemplate

from llm import chatbot_model
from schemas import EvalResult

SYSTEM_PROMPT = (
  "You are a strict QA evaluator for a RAG-based FAQ chatbot. Given the "
  "user's question, the generated answer, and the chunks retrieved to "
  "produce it, score the answer from 0 to 10 based on:\n"
  "- Relevance: do the retrieved chunks actually relate to the question?\n"
  "- Precision: is the answer accurate and grounded only in the chunks "
  "(no invented facts)?\n"
  "- Completeness: does the answer fully address the question given what "
  "the chunks contain?\n\n"
  "Be strict: a vague or partially unsupported answer should not score above 6. "
  "Justify the score in one or two sentences."
)

prompt = ChatPromptTemplate.from_messages([
  ("system", SYSTEM_PROMPT),
  ("human",
   "Question: {question}\n\n"
   "Answer: {answer}\n\n"
   "Retrieved chunks:\n{chunks}"),
])


def format_chunks(chunks_related):
  return "\n\n".join(
    f"[{i + 1}] {chunk.content}" for i, chunk in enumerate(chunks_related)
  )


def evaluate_response(user_question, system_answer, chunks_related):
  chain = prompt | chatbot_model().with_structured_output(EvalResult)
  return chain.invoke({
    "question": user_question,
    "answer": system_answer,
    "chunks": format_chunks(chunks_related),
  })
