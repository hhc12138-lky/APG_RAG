import logging
from pathlib import Path
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker, declarative_base
from app.core.config import settings
from app.core.logger import get_logger

# 设置 SQLAlchemy 日志级别为 WARNING，这样就不会显示 INFO 级别的 SQL 查询日志
logging.getLogger('sqlalchemy.engine').setLevel(logging.WARNING)

logger = get_logger(service="database")

database_url = settings.get_database_url()
url = make_url(database_url)
engine_kwargs = {
    "echo": False,
}

if url.drivername.startswith("sqlite"):
    if url.database:
        Path(url.database).parent.mkdir(parents=True, exist_ok=True)
    engine_kwargs["connect_args"] = {"check_same_thread": False}
else:
    engine_kwargs["pool_pre_ping"] = True
    engine_kwargs["pool_size"] = 5
    engine_kwargs["max_overflow"] = 10

# 创建sqlalchemy异步引擎
engine = create_async_engine(database_url, **engine_kwargs)

class _EmptyScalarResult:
    def all(self):
        return []

class _EmptyResult:
    def scalar_one_or_none(self):
        return None

    def scalars(self):
        return _EmptyScalarResult()

    def all(self):
        return []

_EMPTY_RESULT = _EmptyResult()


class SafeAsyncSession(AsyncSession):
    _warned_unavailable = False

    async def ensure_connection(self) -> bool:
        if getattr(self, "_db_checked", False):
            return not getattr(self, "_db_unavailable", False)
        self._db_checked = True
        try:
            await super().execute(text("SELECT 1"))
            return True
        except SQLAlchemyError as exc:
            self._db_unavailable = True
            self._warn_unavailable(exc)
            return False

    def _warn_unavailable(self, exc: Exception) -> None:
        if not SafeAsyncSession._warned_unavailable:
            logger.warning(f"SQL 服务不可用，已进入降级模式: {exc}")
            SafeAsyncSession._warned_unavailable = True

    async def execute(self, *args, **kwargs):
        if getattr(self, "_db_unavailable", False):
            return _EMPTY_RESULT
        try:
            return await super().execute(*args, **kwargs)
        except SQLAlchemyError as exc:
            self._db_unavailable = True
            self._warn_unavailable(exc)
            return _EMPTY_RESULT

    async def commit(self):
        if getattr(self, "_db_unavailable", False):
            return None
        try:
            return await super().commit()
        except SQLAlchemyError as exc:
            self._db_unavailable = True
            self._warn_unavailable(exc)
            return None

    async def refresh(self, instance, *args, **kwargs):
        if getattr(self, "_db_unavailable", False):
            return None
        try:
            return await super().refresh(instance, *args, **kwargs)
        except SQLAlchemyError as exc:
            self._db_unavailable = True
            self._warn_unavailable(exc)
            return None

    async def delete(self, instance):
        if getattr(self, "_db_unavailable", False):
            return None
        try:
            return await super().delete(instance)
        except SQLAlchemyError as exc:
            self._db_unavailable = True
            self._warn_unavailable(exc)
            return None

    async def rollback(self):
        if getattr(self, "_db_unavailable", False):
            return None
        try:
            return await super().rollback()
        except SQLAlchemyError as exc:
            self._db_unavailable = True
            self._warn_unavailable(exc)
            return None

    def add(self, instance, _warn=True):
        if getattr(self, "_db_unavailable", False):
            return None
        return super().add(instance, _warn=_warn)

# 创建异步会话工厂
AsyncSessionLocal = sessionmaker(
    bind=engine,
    class_=SafeAsyncSession,
    expire_on_commit=False
)

# 创建基类
Base = declarative_base()

# 获取数据库会话的依赖函数
async def get_db():
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close() 
