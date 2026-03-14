from pydantic_settings import BaseSettings
from pydantic import field_validator
from enum import Enum
from pathlib import Path

# 获取项目根目录
ROOT_DIR = Path(__file__).parent.parent.parent
ENV_FILE = ROOT_DIR / ".env"
DEFAULT_SQLITE_PATH = ROOT_DIR / "data" / "SQLite_database"
DEFAULT_SQLITE_URL = f"sqlite+aiosqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"

class ServiceType(str, Enum):
    DEEPSEEK = "deepseek"
    OPENAI = "openai"
    APG = "apg"

class Settings(BaseSettings):
    # Deepseek settings
    DEEPSEEK_API_KEY: str
    DEEPSEEK_BASE_URL: str
    DEEPSEEK_CHAT_MODEL: str
    APG_MODEL: str = ""
    
    # Vision Model settings (独立配置)
    VISION_API_KEY: str
    VISION_BASE_URL: str
    VISION_MODEL: str
    
    # Embedding model setting 
    EMBEDDING_BASE_URL: str
    EMBEDDING_API_KEY: str
    EMBEDDING_MODEL: str 

    # Service selection
    CHAT_SERVICE: ServiceType = ServiceType.DEEPSEEK
    APG_SERVICE: ServiceType = ServiceType.APG
    EMBEDDING_SERVICE: ServiceType = ServiceType.OPENAI
    
    # Database settings
    DATABASE_URL: str = DEFAULT_SQLITE_URL
    DB_HOST: str = ""
    DB_PORT: int = 3306
    DB_USER: str = ""
    DB_PASSWORD: str = ""
    DB_NAME: str = ""
    
    # JWT settings
    SECRET_KEY: str = "your-secret-key"  # 在生产环境中使用安全的密钥
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    # Embedding settings 
    EMBEDDING_THRESHOLD: float = 0.90  # 语义相似度阈值
    
    def get_database_url(self) -> str:
        if self.DATABASE_URL:
            return self.DATABASE_URL
        if self.DB_HOST and self.DB_USER and self.DB_NAME:
            return f"mysql+aiomysql://{self.DB_USER}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        return DEFAULT_SQLITE_URL
    
    @field_validator(
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_CHAT_MODEL",
        "VISION_API_KEY",
        "VISION_BASE_URL",
        "VISION_MODEL",
        "EMBEDDING_BASE_URL",
        "EMBEDDING_API_KEY",
        "EMBEDDING_MODEL",
        mode="before",
    )
    @classmethod
    def _normalize_env_strings(cls, value):
        if not isinstance(value, str):
            return value
        normalized = value.strip()
        if len(normalized) >= 2 and normalized[0] == normalized[-1] and normalized[0] in {"'", '"'}:
            normalized = normalized[1:-1].strip()
        return normalized
    
    class Config:
        env_file = str(ENV_FILE)  # 使用绝对路径
        env_file_encoding = "utf-8"
        case_sensitive = True

settings = Settings() 
