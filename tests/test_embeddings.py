from unittest.mock import patch

import embeddings


def test_get_embeddings_model_uses_expected_model_and_key():
  with patch("embeddings.OpenAIEmbeddings") as mock_cls:
    embeddings.get_embeddings_model()

  mock_cls.assert_called_once_with(
    openai_api_key=embeddings.OPENAI_API_KEY,
    model="text-embedding-3-small",
  )
