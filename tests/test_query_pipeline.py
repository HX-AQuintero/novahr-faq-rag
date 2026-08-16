from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

import query
from schemas import EvalResult, QueryResult


def _fake_results():
  doc = Document(page_content="chunk content", metadata={"source": "data/faq_document.txt"})
  return [(doc, 0.42)]


def test_answer_question_returns_valid_query_result():
  with patch("query.build_vector_store") as mock_build_store, \
       patch("query.generate_answer") as mock_generate_answer:
    mock_vector_db = MagicMock()
    mock_vector_db.similarity_search_with_score.return_value = _fake_results()
    mock_build_store.return_value = mock_vector_db
    mock_generate_answer.return_value = "the answer"

    result = query.answer_question("some question", top_k=1)

  assert isinstance(result, QueryResult)
  assert result.user_question == "some question"
  assert result.system_answer == "the answer"
  assert len(result.chunks_related) == 1
  assert result.chunks_related[0].content == "chunk content"
  assert result.chunks_related[0].source == "data/faq_document.txt"
  assert result.chunks_related[0].score == 0.42
  assert result.evaluation is None


def test_answer_question_raises_when_index_is_empty():
  with patch("query.build_vector_store") as mock_build_store:
    mock_vector_db = MagicMock()
    mock_vector_db.similarity_search_with_score.return_value = []
    mock_build_store.return_value = mock_vector_db

    with pytest.raises(ValueError):
      query.answer_question("some question")


def test_answer_question_with_evaluate_flag_attaches_evaluation():
  fake_eval = EvalResult(score=8, justification="Grounded in the retrieved chunk.")

  with patch("query.build_vector_store") as mock_build_store, \
       patch("query.generate_answer") as mock_generate_answer, \
       patch("query.evaluate_response") as mock_evaluate_response:
    mock_vector_db = MagicMock()
    mock_vector_db.similarity_search_with_score.return_value = _fake_results()
    mock_build_store.return_value = mock_vector_db
    mock_generate_answer.return_value = "the answer"
    mock_evaluate_response.return_value = fake_eval

    result = query.answer_question("some question", evaluate=True)

  mock_evaluate_response.assert_called_once()
  assert result.evaluation == fake_eval
