import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
LLM_MODEL = os.getenv('LLM_MODEL', 'gpt-4o-mini')
TOP_K = int(os.getenv('TOP_K', 5))

_chroma_dir = os.getenv('CHROMA_PERSIST_DIR', os.path.join('storage', 'chroma_db'))
# Anchor relative paths (env or default) to the project root, so it doesn't
# depend on the cwd the script is invoked from.
CHROMA_PERSIST_DIR = _chroma_dir if os.path.isabs(_chroma_dir) else os.path.join(BASE_DIR, _chroma_dir)

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.")

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
SEPARATORS = ["\n\n\n", "\n\n", "\n", ". ", " "]

COLLECTION_NAME = 'hr_faq'

FOLDER_PATH = os.path.join(BASE_DIR, 'data')
