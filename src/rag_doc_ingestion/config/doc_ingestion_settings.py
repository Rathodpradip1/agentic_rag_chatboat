from dotenv import load_dotenv
from pydantic_setting import BaseSettings

#load env variable from .env file
load_dotenv()

class DocIngestionSettings(BaseSettings):
    """"settings for documents ingestion"""
    DOCUMENTS_DIT="str"
    VECTOR_STORE_DIR="str"
    COLLECTION_NAME="str"

    class config:
        env_file=".env"
        env_file_encoding="utf-8"
        extra="allow"


