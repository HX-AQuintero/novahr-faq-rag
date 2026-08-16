from unittest.mock import patch

import vector_store


def test_build_vector_store_uses_config_values():
  with patch("vector_store.Chroma") as mock_chroma, \
       patch("vector_store.get_embeddings_model") as mock_get_embeddings:
    mock_get_embeddings.return_value = "fake-embeddings-model"

    vector_store.build_vector_store()

  mock_chroma.assert_called_once_with(
    collection_name=vector_store.COLLECTION_NAME,
    embedding_function="fake-embeddings-model",
    persist_directory=vector_store.CHROMA_PERSIST_DIR,
  )
