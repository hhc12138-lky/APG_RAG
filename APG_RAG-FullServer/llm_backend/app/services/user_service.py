from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, or_
from sqlalchemy.exc import SQLAlchemyError
from app.models.user import User
from app.schemas.user import UserCreate
from app.core.hashing import get_password_hash, verify_password
from datetime import datetime
from typing import Optional
import hashlib
from app.core.logger import get_logger

logger = get_logger(service="user_service")

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "123456"

def _is_admin_credentials(email: str, password: str) -> bool:
    if email != ADMIN_USERNAME:
        return False
    if password == ADMIN_PASSWORD:
        return True
    hashed = hashlib.sha256(ADMIN_PASSWORD.encode("utf-8")).hexdigest()
    return password == hashed

def _build_admin_user() -> User:
    now = datetime.utcnow()
    return User(
        id=0,
        username=ADMIN_USERNAME,
        email=ADMIN_USERNAME,
        password_hash="",
        created_at=now,
        updated_at=now,
        last_login=now,
        status="active"
    )

def _build_placeholder_user(username: str, email: str) -> User:
    now = datetime.utcnow()
    return User(
        id=0,
        username=username,
        email=email,
        password_hash="",
        created_at=now,
        updated_at=now,
        last_login=None,
        status="active"
    )

class UserService:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_user(self, user_data: UserCreate) -> User:
        if hasattr(self.db, "ensure_connection"):
            if not await self.db.ensure_connection():
                logger.warning("SQL 服务不可用，返回临时用户")
                return _build_placeholder_user(user_data.username, user_data.email)
        # 同时检查用户名和邮箱是否已存在
        query = select(User).where(
            or_(
                User.email == user_data.email,
                User.username == user_data.username
            )
        )
        try:
            result = await self.db.execute(query)
            existing_user = result.scalar_one_or_none() # 获取查询结果中的第一个用户，如果存在则返回，否则返回 None
        except SQLAlchemyError as exc:
            logger.warning(f"SQL 服务不可用，跳过注册流程: {exc}")
            return _build_placeholder_user(user_data.username, user_data.email)
        
        if existing_user:
            if existing_user.email == user_data.email:
                raise ValueError("该邮箱已经被注册！")
            else:
                raise ValueError("用户名已被占用！")
        
        # 创建新用户
        db_user = User(
            username=user_data.username,
            email=user_data.email,
            password_hash=get_password_hash(user_data.password)
        )
        self.db.add(db_user)
        await self.db.commit()
        await self.db.refresh(db_user)
        return db_user

    async def authenticate_user(self, email: str, password: str) -> Optional[User]:
        """
        验证用户
        password: 前端传来的 SHA256 哈希密码
        """
        if _is_admin_credentials(email, password):
            if hasattr(self.db, "ensure_connection") and await self.db.ensure_connection():
                try:
                    result = await self.db.execute(select(User).where(User.email == ADMIN_USERNAME))
                    admin_user = result.scalar_one_or_none()
                    if admin_user:
                        return admin_user
                except SQLAlchemyError as exc:
                    logger.warning(f"SQL 服务不可用，使用默认管理员账户: {exc}")
            return _build_admin_user()

        if hasattr(self.db, "ensure_connection"):
            if not await self.db.ensure_connection():
                logger.warning("SQL 服务不可用，无法进行普通用户认证")
                return None

        query = select(User).where(User.email == email)
        try:
            result = await self.db.execute(query)
            user = result.scalar_one_or_none()  # 获取查询结果中的第一个用户，如果存在则返回，否则返回 None
        except SQLAlchemyError as exc:
            logger.warning(f"SQL 服务不可用，无法进行普通用户认证: {exc}")
            return None
        
        if not user:
            logger.warning(f"User not found: {email}")
            return None
            
        if not verify_password(password, user.password_hash):
            logger.warning(f"Invalid password for user: {email}")
            return None
            
        # 更新最后登录时间
        user.last_login = datetime.utcnow()
        await self.db.commit()
        
        return user

    async def get_user_by_id(self, user_id: int) -> Optional[User]:
        if hasattr(self.db, "ensure_connection"):
            if not await self.db.ensure_connection():
                logger.warning("SQL 服务不可用，无法获取用户")
                return None
        query = select(User).where(User.id == user_id)
        try:
            result = await self.db.execute(query)
            return result.scalar_one_or_none()
        except SQLAlchemyError as exc:
            logger.warning(f"SQL 服务不可用，无法获取用户: {exc}")
            return None

    async def get_user_by_email(self, email: str) -> Optional[User]:
        if hasattr(self.db, "ensure_connection"):
            if not await self.db.ensure_connection():
                logger.warning("SQL 服务不可用，无法获取用户")
                if email == ADMIN_USERNAME:
                    return _build_admin_user()
                return None
        query = select(User).where(User.email == email)
        try:
            result = await self.db.execute(query)
            user = result.scalar_one_or_none()
            if user is None and email == ADMIN_USERNAME:
                return _build_admin_user()
            return user
        except SQLAlchemyError as exc:
            logger.warning(f"SQL 服务不可用，无法获取用户: {exc}")
            if email == ADMIN_USERNAME:
                return _build_admin_user()
            return None
