import os

from chunking import split_documents
from config import FOLDER_PATH
from loader import load_document


def ingest_folder(folder_path=FOLDER_PATH):
  for root, _, filenames in os.walk(folder_path): # Iterate over the files in the path
    for filename in filenames:
      file_path = os.path.join(root, filename) # Construct the full path to the file
      try:
        loader = load_document(file_path) # Instantiate the correct loader for the file
        print(f"Loader for {filename}: {loader}")
        split_documents(loader) # Split and ingest
      except ValueError as e:
        print(e)


if __name__ == '__main__':
  ingest_folder()
