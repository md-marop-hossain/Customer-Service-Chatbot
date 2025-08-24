# settings.py (Pydantic v2 compatible)
from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    OPENAI_API_KEY: str

    # Paths
    DATA_DIR: str = "data"
    INDEX_DIR: str = "index"

    # Simple API key for backend routes
    RAG_API_KEY: Optional[str] = None

    # Retrieval sizes
    K_FAISS: int = 30         # dense candidates
    K_BM25: int = 50          # lexical candidates
    K_MERGED: int = 20        # after fusion
    K_PROMPT: int = 8         # sent to LLM

    # Score fusion weight (dense vs BM25)
    FUSION_ALPHA: float = 0.6

    # Low-confidence threshold for max dense similarity
    CONF_MIN: float = 0.20

    # OCR threshold (min native chars before OCR)
    OCR_THRESHOLD: int = 50

    # Optional OCR env (Windows users)
    TESSDATA_PREFIX: Optional[str] = None
    TESSERACT_CMD: Optional[str] = None

    class Config:
        env_file = ".env"

settings = Settings()
