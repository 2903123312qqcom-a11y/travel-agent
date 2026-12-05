"""
全局配置文件
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

# 加载环境变量（明确指定.env文件路径）
env_path = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=env_path, override=True)

# DeepSeek API配置（用于R1推理模型）
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# DashScope API配置（用于Qwen模型和Embedding）
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
QWEN3_API_BASE = "https://llm-y08x5uyn0avkha2d.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"

# LangSmith配置（可选，仅用于调试）
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "false")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", "")

# 模型配置
QWEN3_MODEL = "qwen-plus"  # 使用DashScope API
QWEN3_TEMPERATURE = 0.7

R1_MODEL = "deepseek-reasoner"
R1_TEMPERATURE = 0.1

# Embedding模型 - 使用与原始项目相同的模型
EMBEDDING_MODEL = "text-embedding-v3"

# RAG配置
CHROMA_PERSIST_DIR = PROJECT_ROOT.parent / "aggentic_RAG" / "data" / "travel_vectordb"
RAG_CHUNK_SIZE = 500
RAG_CHUNK_OVERLAP = 50
RAG_SEARCH_K = 3
RAG_BATCH_SIZE = 10  # ChromaDB批量载入大小，如遇到API限制可调小

# MCP配置
MCP_CONFIG_PATH = str(PROJECT_ROOT / "config" / "servers_config.json")

# MCP 时间预算（秒）；超时取消后仍需完成连接清理。
def _positive_timeout(name: str, default: str) -> float:
    value = float(os.getenv(name, default))
    if not 0 < value < float("inf"):
        raise ValueError(f"{name} 必须是有限正数")
    return value

MCP_CONNECT_TIMEOUT = _positive_timeout("MCP_CONNECT_TIMEOUT", "5")
MCP_CALL_TIMEOUT = _positive_timeout("MCP_CALL_TIMEOUT", "15")
MCP_TOTAL_TIMEOUT = _positive_timeout("MCP_TOTAL_TIMEOUT", "45")
MCP_MAX_RETRIES = int(os.getenv("MCP_MAX_RETRIES", "2"))
if MCP_MAX_RETRIES < 0:
    raise ValueError("MCP_MAX_RETRIES 不能小于零")
