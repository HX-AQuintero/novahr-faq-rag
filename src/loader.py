import os

from langchain_community.document_loaders import (
  Docx2txtLoader, PyPDFLoader, TextLoader
)

loader_classes = {
  'docx': Docx2txtLoader,
  'pdf': PyPDFLoader,
  'txt': lambda path: TextLoader(path, encoding='utf-8')
}

def load_document(filename):
  if not os.path.isfile(filename):
    raise FileNotFoundError(f"File not found: {filename}")

  _, file_extension = os.path.splitext(filename) # Extract the file extension
  file_extension = file_extension.lstrip('.') # Remove the leading dot from the extension

  loader_class = loader_classes.get(file_extension) # Get the loader class from the dictionary

  if loader_class:
    return loader_class(filename) # Instantiate and return the correct loader
  else:
    raise ValueError(f"No loader available for file extension '{file_extension}'")