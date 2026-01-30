from pydantic import BaseSettings

class Settings(BaseSettings):
    gemini_api_key: str | None = None
    chroma_db_dir: str | None = None

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()
