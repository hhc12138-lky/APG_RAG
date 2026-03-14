from app.core.config import settings, ServiceType
from app.services.deepseek_service import DeepseekService
from app.services.apg_service import ApgService
from threading import Lock


class LLMFactory:
    _apg_service: ApgService | None = None
    _apg_lock = Lock()

    @staticmethod
    def create_chat_service():
        """创建聊天服务实例"""
        if settings.CHAT_SERVICE == ServiceType.DEEPSEEK:
            # 如果.env文件中CHAT_SERVICE设置为DEEPSEEK，则使用DeepseekService
            return DeepseekService(settings.DEEPSEEK_CHAT_MODEL)
        else:
            # 其他服务类型默认使用OpenAI风格接口的服务
            return DeepseekService(settings.DEEPSEEK_CHAT_MODEL)

    @classmethod
    def create_apg_service(cls):
        """创建 APG 服务实例"""
        if cls._apg_service is not None:
            return cls._apg_service

        with cls._apg_lock:
            if cls._apg_service is None:
                cls._apg_service = ApgService()
        return cls._apg_service
    
