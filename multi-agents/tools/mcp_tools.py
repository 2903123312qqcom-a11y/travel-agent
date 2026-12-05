"""
MCP工具封装 - 基于client.py实现
"""
from langchain_core.tools import Tool
from typing import Optional, Dict, Any, List
import json
import os
import ssl
import httpx
from pathlib import Path
import sys
import warnings
import asyncio
import logging
import random
import time
import uuid

try:
    import httpx2
except ImportError:
    httpx2 = None

_HTTP_LIBRARIES = [httpx] + ([httpx2] if httpx2 is not None else [])
_HTTP_STATUS_ERRORS = tuple(lib.HTTPStatusError for lib in _HTTP_LIBRARIES)
_HTTP_TRANSIENT_ERRORS = tuple(
    error_type for lib in _HTTP_LIBRARIES
    for error_type in (lib.TimeoutException, lib.NetworkError, lib.RemoteProtocolError)
)

# 配置日志来静默MCP客户端的警告
logging.getLogger('mcp').setLevel(logging.ERROR)
logging.getLogger('anyio').setLevel(logging.ERROR)
logging.getLogger('asyncio').setLevel(logging.ERROR)

# suppress async generator warnings and MCP client cleanup errors
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*async_generator.*')
warnings.filterwarnings('ignore', category=RuntimeWarning, message=".*generator didn't stop.*")
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*unhandled errors in a TaskGroup.*')
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*Attempted to exit cancel scope.*')
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import (
    PROJECT_ROOT, MCP_CONFIG_PATH, MCP_CONNECT_TIMEOUT,
    MCP_CALL_TIMEOUT, MCP_TOTAL_TIMEOUT, MCP_MAX_RETRIES,
)

# 尝试导入agents.mcp，如果失败提供详细错误
try:
    from agents.mcp import MCPServerSse, MCPServerStdio
except ImportError as e:
    print(f"\n❌ 导入agents.mcp失败: {e}")
    print(f"🔍 Python解释器: {sys.executable}")
    print(f"🔍 sys.path前5项:")
    for i, p in enumerate(sys.path[:5]):
        print(f"  {i+1}. {p}")
    
    # 尝试查找agents包是否存在
    try:
        import agents
        print(f"✅ agents包找到: {agents.__file__}")
        print(f"❌ 但agents.mcp模块不存在")
    except ImportError:
        print(f"❌ agents包未安装")
    
    raise ImportError(
        f"\n\nopenai-agents包未正确安装或agents.mcp模块不可用\n"
        f"Python: {sys.executable}\n"
        f"请运行: pip install openai-agents"
    ) from e

# 绕过代理直连ModelScope（避免VPN代理导致SSL问题）
os.environ['NO_PROXY'] = os.environ.get('NO_PROXY', '') + ',modelscope.net,api-inference.modelscope.net'

# 创建不验证SSL的httpx客户端（仅用于开发/测试）
def create_insecure_httpx_client():
    """创建禁用SSL验证的httpx客户端"""
    return httpx.AsyncClient(
        verify=False, 
        timeout=60.0,  # 增加超时时间到60秒
        limits=httpx.Limits(max_keepalive_connections=10, max_connections=20)  # 增加连接池
    )

def normalize_mcp_result(result) -> str:
    payload = (
        result.model_dump(mode="json", by_alias=True)
        if hasattr(result, "model_dump")
        else result
    )
    if not isinstance(payload, dict):
        raise TypeError("MCP 返回格式异常")

    blocks = payload.get("content")
    if not isinstance(blocks, list):
        raise TypeError("MCP content 必须是列表")

    text = "\n".join(
        block["text"]
        for block in blocks
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    )

    failed = payload.get(
        "isError", payload.get("is_error", False)
    )
    if failed:
        return json.dumps({
            "error": text or "远程工具执行失败",
            "error_code": "MCP_TOOL_ERROR",
        }, ensure_ascii=False)

    data = payload.get(
        "structuredContent", payload.get("structured_content")
    )
    if data is not None:
        return json.dumps(data, ensure_ascii=False)

    if text:
        return text

    return json.dumps({"content": blocks}, ensure_ascii=False)


def _is_retryable_error(error: BaseException) -> bool:
    """只重试临时传输错误，兼容 SDK 包装过的异常。"""
    if isinstance(error, BaseExceptionGroup):
        return bool(error.exceptions) and all(
            _is_retryable_error(item) for item in error.exceptions
        )

    visited = set()
    while error is not None and id(error) not in visited:
        visited.add(id(error))
        if isinstance(error, _HTTP_STATUS_ERRORS):
            return error.response.status_code in {408, 429, 500, 502, 503, 504}
        if isinstance(error, (
            TimeoutError, ConnectionError, *_HTTP_TRANSIENT_ERRORS,
        )):
            return True
        # 当前 MCP SDK：请求超时或连接关闭；重试必须创建新连接。
        if getattr(getattr(error, "error", None), "code", None) in {-32001, -32000}:
            return True
        error = error.__cause__
    return False


class MCPToolManager:
    """仅保存配置；每次尝试在当前任务中建立、使用并关闭连接。"""

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or MCP_CONFIG_PATH
        self.server_configs = {}
        self.connect_timeout = MCP_CONNECT_TIMEOUT
        self.call_timeout = MCP_CALL_TIMEOUT
        self.total_timeout = MCP_TOTAL_TIMEOUT

    async def initialize(self):
        with open(self.config_path, encoding="utf-8") as file:
            config = json.load(file)
        services = config.get("mcp_servers", [])
        if not isinstance(services, list):
            raise ValueError("mcp_servers 必须是列表")
        configs = {}
        for service in services:
            if not isinstance(service, dict):
                raise ValueError("MCP 服务配置必须是对象")
            if not service.get("enabled", True):
                continue
            name = service.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("MCP 服务缺少名称")
            if name in configs:
                raise ValueError(f"重复的 MCP 服务名称：{name}")
            configs[name] = dict(service)
        self.server_configs = configs

    def _create_server(self, service):
        common = dict(
            name=service["name"],
            client_session_timeout_seconds=self.call_timeout,
            max_retry_attempts=0,
        )
        transport = service.get("transport", "sse")
        if transport == "stdio":
            params = {"command": service["command"], "args": service.get("args", [])}
            for key in ("env", "cwd", "encoding"):
                if key in service:
                    params[key] = service[key]
            return MCPServerStdio(params=params, **common)
        if transport != "sse":
            raise ValueError(f"不支持的 MCP 传输方式：{transport}")
        params = {
            "url": service["url"],
            "timeout": self.connect_timeout,
            "sse_read_timeout": self.call_timeout,
        }
        if service.get("headers"):
            params["headers"] = service["headers"]
        return MCPServerSse(params=params, **common)

    async def _call_once(self, server_name, tool_name, arguments):
        async with asyncio.timeout(self.call_timeout):
            async with self._create_server(self.server_configs[server_name]) as server:
                raw = await server.call_tool(tool_name, arguments=arguments)
        return normalize_mcp_result(raw)

    async def call_tool(self, server_name: str, tool_name: str,
                        max_retries: int = MCP_MAX_RETRIES, **kwargs) -> str:
        if not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries 必须是非负整数")
        request_id = uuid.uuid4().hex
        started = time.monotonic()
        attempts = 0
        last_error = None
        retryable = False
        error_code = "MCP_CALL_FAILED"
        if server_name not in self.server_configs:
            return json.dumps({
                "error": f"MCP 服务 {server_name} 未配置或未启用",
                "error_code": "SERVER_NOT_CONNECTED", "attempts": 0,
                "retries": 0, "retryable": False, "request_id": request_id,
            }, ensure_ascii=False)
        try:
            async with asyncio.timeout(self.total_timeout):
                for attempt in range(max_retries + 1):
                    if attempt:
                        await asyncio.sleep(
                            min(0.5 * 2 ** (attempt - 1), 4.0)
                            + random.uniform(0, 0.25)
                        )
                    attempts += 1
                    try:
                        result = await self._call_once(server_name, tool_name, kwargs)
                        logging.getLogger(__name__).info(
                            "MCP request_id=%s server=%s tool=%s attempts=%s elapsed_ms=%s",
                            request_id, server_name, tool_name, attempts,
                            round((time.monotonic() - started) * 1000),
                        )
                        return result
                    except Exception as error:
                        last_error = error
                        retryable = _is_retryable_error(error)
                        if not retryable:
                            break
        except TimeoutError as error:
            last_error = error
            retryable = True
            error_code = "MCP_TOTAL_TIMEOUT"
        except asyncio.CancelledError:
            logging.getLogger(__name__).info("MCP cancelled request_id=%s", request_id)
            raise
        elapsed_ms = round((time.monotonic() - started) * 1000)
        logging.getLogger(__name__).warning(
            "MCP failed request_id=%s server=%s tool=%s code=%s attempts=%s elapsed_ms=%s type=%s",
            request_id, server_name, tool_name, error_code, attempts, elapsed_ms,
            type(last_error).__name__,
        )
        # 原始异常可能包含带凭据的 URL；通过请求编号关联运行日志。
        return json.dumps({
            "error": "查询超出总时间预算" if error_code == "MCP_TOTAL_TIMEOUT"
                     else f"工具调用失败（{type(last_error).__name__}）",
            "error_code": error_code, "server": server_name, "tool": tool_name,
            "error_type": type(last_error).__name__, "attempts": attempts,
            "retries": max(0, attempts - 1), "retryable": retryable,
            "request_id": request_id, "elapsed_ms": elapsed_ms,
        }, ensure_ascii=False)

    async def list_tools(self, server_name: str) -> List[str]:
        if server_name not in self.server_configs:
            return []
        try:
            async with asyncio.timeout(min(self.call_timeout, self.total_timeout)):
                async with self._create_server(self.server_configs[server_name]) as server:
                    tools = await server.list_tools()
            return [tool.name if hasattr(tool, "name") else str(tool) for tool in tools]
        except Exception as error:
            logging.getLogger(__name__).warning(
                "MCP list_tools failed server=%s type=%s", server_name, type(error).__name__
            )
            return []


async def get_mcp_manager() -> MCPToolManager:
    manager = MCPToolManager()
    await manager.initialize()
    return manager


def create_12306_tool(manager: MCPToolManager) -> Tool:
    """创建12306工具 - 获取当前日期"""
    
    async def get_current_date() -> str:
        """获取当前日期
        
        Returns:
            当前日期 (YYYY-MM-DD格式)
        """
        return await manager.call_tool(
            "12306 Server",
            "get-current-date"
        )
    
    return Tool(
        name="12306获取日期",
        description="获取当前日期，用于查询火车票等操作",
        func=lambda *args, **kwargs: "请使用异步调用",
        coroutine=get_current_date
    )


def create_gaode_tool(manager: MCPToolManager) -> Tool:
    """创建高德地图地理编码工具"""
    
    async def geocode_address(address: str) -> str:
        """地理编码 - 将地址转换为经纬度
        
        Args:
            address: 地址名称（如"北京天安门"）
            
        Returns:
            地理编码结果（包含经纬度、行政区划等）
        """
        return await manager.call_tool(
            "Gaode Server",
            "maps_geo",
            address=address
        )
    
    return Tool(
        name="高德地图",
        description="将地址转换为经纬度坐标。输入: address(地址名称)",
        func=lambda *args, **kwargs: "请使用异步调用",
        coroutine=geocode_address
    )


async def get_all_mcp_tools() -> List[Tool]:
    """获取所有MCP工具"""
    manager = await get_mcp_manager()
    
    return [
        create_12306_tool(manager),
        create_gaode_tool(manager),
    ]


async def query_remote_calendar(query_date: str) -> str:
    manager = await get_mcp_manager()
    return await manager.call_tool("bazi Server", "predict", date=query_date)
