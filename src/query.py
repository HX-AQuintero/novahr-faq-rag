import argparse

from config import TOP_K
from evaluator import evaluate_response
from llm import generate_answer
from schemas import ChunkRef, QueryResult
from vector_store import build_vector_store


def retrieve_chunks(vector_db, question, top_k=TOP_K):
  return vector_db.similarity_search_with_score(question, k=top_k)


def answer_question(question, top_k=TOP_K, evaluate=False):
  vector_db = build_vector_store()
  results = retrieve_chunks(vector_db, question, top_k)

  if not results:
    raise ValueError("No chunks found in the vector store. Run build_index.py first.")

  answer = generate_answer(question, [doc for doc, _ in results])

  chunks_related = [
    ChunkRef(content=doc.page_content, source=doc.metadata.get("source"), score=score)
    for doc, score in results
  ]

  result = QueryResult(
    user_question=question,
    system_answer=answer,
    chunks_related=chunks_related,
  )

  if evaluate:
    result.evaluation = evaluate_response(question, answer, chunks_related)

  return result


def parse_args():
  parser = argparse.ArgumentParser(description="Query the FAQ RAG chatbot")
  parser.add_argument("--question", required=True, help="User question")
  parser.add_argument("--top-k", type=int, default=TOP_K, help="Number of chunks to retrieve")
  parser.add_argument("--output", help="Optional path to save the JSON result")
  parser.add_argument("--evaluate", action="store_true", help="Score the answer with the evaluator agent")
  return parser.parse_args()


if __name__ == "__main__":
  args = parse_args()
  result = answer_question(args.question, args.top_k, evaluate=args.evaluate)
  output_json = result.model_dump_json(indent=2)

  print(output_json)

  if args.output:
    with open(args.output, "w", encoding="utf-8") as f:
      f.write(output_json)
