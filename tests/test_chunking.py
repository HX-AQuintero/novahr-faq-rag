import os
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

import chunking
from config import CHUNK_OVERLAP, CHUNK_SIZE, FOLDER_PATH
from loader import load_document


def _fake_loader(text):
  loader = MagicMock()
  loader.load.return_value = [Document(page_content=text)]
  return loader


def test_text_splitter_uses_config_values():
  assert chunking.text_splitter._chunk_size == CHUNK_SIZE
  assert chunking.text_splitter._chunk_overlap == CHUNK_OVERLAP


def test_split_documents_ingests_chunks_into_vector_store():
  long_text = "\n\n".join(f"Paragraph number {i}. " * 3 for i in range(80))
  loader = _fake_loader(long_text)

  with patch("chunking.build_vector_store") as mock_build_store:
    mock_vector_db = MagicMock()
    mock_build_store.return_value = mock_vector_db

    chunks = chunking.split_documents(loader)

  assert len(chunks) > 1
  assert all(chunk.page_content.strip() for chunk in chunks)
  mock_vector_db.add_documents.assert_called_once_with(chunks)


def test_real_faq_document_produces_at_least_20_chunks():
  loader = load_document(os.path.join(FOLDER_PATH, "faq_document.txt"))
  docs = loader.load()

  chunks = chunking.text_splitter.split_documents(docs)

  assert len(chunks) >= 20
  assert all(chunk.page_content.strip() for chunk in chunks)
