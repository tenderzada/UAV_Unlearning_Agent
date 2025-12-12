"""
配置文件
"""
import os
from typing import Optional

# ============================================================================
# 用户配置区域 - 请在此处填写您的API Key
# ============================================================================
# 
# 方式1: 直接在此处填写您的OpenRouter API Key（推荐）
# 将下面的空字符串替换为您的API Key，例如:
# OPENROUTER_API_KEY_HERE = "sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
#
OPENROUTER_API_KEY_HERE = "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"  # ← 请在此处填写您的API Key

# 
# 方式2: 如果不想在代码中填写，也可以通过环境变量设置
# Windows PowerShell: $env:OPENROUTER_API_KEY="your-api-key"
# Linux/Mac: export OPENROUTER_API_KEY="your-api-key"
# 
# 注意: 如果在此处填写了API Key，将优先使用此处的配置
#       如果此处为空，则从环境变量读取
# ============================================================================

class Config:
    """配置类"""
    
    # OpenRouter API配置
    # 优先使用上面填写的API Key，如果没有则从环境变量读取
    OPENROUTER_API_KEY: Optional[str] = OPENROUTER_API_KEY_HERE if OPENROUTER_API_KEY_HERE else os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_API_URL: str = "https://openrouter.ai/api/v1/chat/completions"
    
    # ReAct配置
    REACT_MAX_ITERATIONS: int = 10
    
    # 无人机配置
    DRONE_UPDATE_INTERVAL: float = 1.0  # 状态更新间隔（秒）
    
    # 模型配置
    MODEL_CONFIDENCE_THRESHOLD: float = 0.7
    
    # 日志配置
    LOG_LEVEL: str = "INFO"
    LOG_FILE: Optional[str] = None
    
    @classmethod
    def set_openrouter_api_key(cls, api_key: str):
        """设置OpenRouter API Key"""
        cls.OPENROUTER_API_KEY = api_key
        os.environ["OPENROUTER_API_KEY"] = api_key
    
    @classmethod
    def get_openrouter_api_key(cls) -> Optional[str]:
        """获取OpenRouter API Key"""
        return cls.OPENROUTER_API_KEY

