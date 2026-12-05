"""
对话历史管理模块
- SQLite 数据库持久化
- 支持多用户、多会话
- 会话管理
"""
import sqlite3
import json
import asyncio
from datetime import datetime
from uuid import uuid4
from typing import Dict, Any, List, Optional
from pathlib import Path
from dataclasses import dataclass, asdict
from config.settings import PROJECT_ROOT


@dataclass
class ChatMessage:
    """单条聊天消息"""
    session_id: str
    user_id: str
    message_type: str  # "user" or "ai"
    content: str
    timestamp: str
    metadata: Optional[str] = None  # JSON 格式的元数据


@dataclass
class ChatSession:
    """聊天会话"""
    session_id: str
    user_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class ChatHistoryManager:
    """对话历史管理器"""
    
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or (PROJECT_ROOT / "data" / "chat_history.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_database()
    
    def _get_connection(self):
        """获取数据库连接"""
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn
    
    def _init_database(self):
        """初始化数据库表"""
        conn = self._get_connection()
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            cursor = conn.cursor()
            
            # 创建会话表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    message_count INTEGER DEFAULT 0
                )
            """)
            
            # 创建消息表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    message_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    metadata TEXT,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id)
                )
            """)
            
            # 创建索引（单独创建）
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON chat_sessions(user_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_updated_at ON chat_sessions(updated_at)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_session_id ON chat_messages(session_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_user_id ON chat_messages(user_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_timestamp ON chat_messages(timestamp)")
            
            cursor.execute("""CREATE TABLE IF NOT EXISTS conversation_states (
                session_id TEXT PRIMARY KEY REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
                state_json TEXT NOT NULL)""")
            conn.commit()
            print("✅ 对话历史数据库初始化完成")
        except Exception as e:
            print(f"❌ 数据库初始化失败: {e}")
            import traceback
            traceback.print_exc()
            raise
        finally:
            conn.close()
    
    def create_session(self, user_id: Optional[str] = None, title: Optional[str] = None) -> str:
        """创建新会话"""
        user_id = self._require_user(user_id)
        now = datetime.now().isoformat()
        
        if not title:
            title = f"对话 {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        
        session_id = uuid4().hex
        
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO chat_sessions (session_id, user_id, title, created_at, updated_at, message_count)
                VALUES (?, ?, ?, ?, ?, 0)
            """, (session_id, user_id, title, now, now))
            conn.commit()
            print(f"✅ 新会话已创建: {session_id}")
            return session_id
        finally:
            conn.close()
    
    def add_message(self, session_id: str, message_type: str, content: str, 
                   user_id: Optional[str] = None, metadata: Optional[Dict] = None, state: Optional[Dict] = None) -> int:
        """添加一条消息"""
        user_id = self._require_user(user_id)
        if message_type not in {"user", "ai"}:
            raise ValueError("无效的消息类型")
        now = datetime.now().isoformat()
        metadata_json = json.dumps(metadata, ensure_ascii=False) if metadata else None
        
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            conn.execute("BEGIN IMMEDIATE")
            self._owned(conn, session_id, user_id)
            # 插入消息
            cursor.execute("""
                INSERT INTO chat_messages (session_id, user_id, message_type, content, timestamp, metadata)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (session_id, user_id, message_type, content, now, metadata_json))
            
            message_id = cursor.lastrowid
            
            # 更新会话的更新时间和消息计数
            cursor.execute("""
                UPDATE chat_sessions 
                SET updated_at = ?, message_count = message_count + 1
                WHERE session_id = ?
            """, (now, session_id))
            
            if state is not None:
                conn.execute("INSERT OR REPLACE INTO conversation_states VALUES (?,?)",
                             (session_id, json.dumps(state, ensure_ascii=False)))
            conn.commit()
            print(f"✅ 消息已保存: session={session_id}, type={message_type}, id={message_id}")
            return message_id
        finally:
            conn.close()
    
    def get_session_messages(self, session_id: str, user_id: str) -> List[ChatMessage]:
        """获取会话的所有消息"""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            conn.execute("BEGIN")
            self._owned(conn, session_id, user_id)
            cursor.execute("""
                SELECT session_id, user_id, message_type, content, timestamp, metadata
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id ASC
            """, (session_id,))
            
            rows = cursor.fetchall()
            messages = [
                ChatMessage(
                    session_id=row["session_id"],
                    user_id=row["user_id"],
                    message_type=row["message_type"],
                    content=row["content"],
                    timestamp=row["timestamp"],
                    metadata=row["metadata"]
                )
                for row in rows
            ]
            print(f"📥 从会话 {session_id} 加载了 {len(messages)} 条消息")
            return messages
        finally:
            conn.close()
    
    def get_user_sessions(self, user_id: Optional[str] = None, limit: int = 50) -> List[ChatSession]:
        """获取用户的所有会话，按更新时间倒序"""
        user_id = self._require_user(user_id)
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT session_id, user_id, title, created_at, updated_at, message_count
                FROM chat_sessions
                WHERE user_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
            """, (user_id, limit))
            
            rows = cursor.fetchall()
            sessions = [
                ChatSession(
                    session_id=row["session_id"],
                    user_id=row["user_id"],
                    title=row["title"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    message_count=row["message_count"]
                )
                for row in rows
            ]
            print(f"📊 为用户 {user_id} 找到了 {len(sessions)} 个会话")
            return sessions
        finally:
            conn.close()
    
    def update_session_title(self, session_id: str, title: str, user_id: str):
        """更新会话标题"""
        title = title.strip()
        if not title or len(title) > 100:
            raise ValueError("会话名称须为 1–100 个字符")
        now = datetime.now().isoformat()
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            conn.execute("BEGIN IMMEDIATE")
            self._owned(conn, session_id, user_id)
            cursor.execute("""
                UPDATE chat_sessions 
                SET title = ?, updated_at = ?
                WHERE session_id = ?
            """, (title, now, session_id))
            conn.commit()
        finally:
            conn.close()
    
    def delete_session(self, session_id: str, user_id: str):
        """删除会话及其所有消息"""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            conn.execute("BEGIN IMMEDIATE")
            self._owned(conn, session_id, user_id)
            cursor.execute("DELETE FROM conversation_states WHERE session_id=?", (session_id,))
            # 先删除消息
            cursor.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            
            # 再删除会话
            cursor.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))
            
            conn.commit()
            print(f"✅ 会话已删除: {session_id}")
        finally:
            conn.close()
    
    def get_last_session(self, user_id: Optional[str] = None) -> Optional[ChatSession]:
        """获取用户最近的一个会话"""
        sessions = self.get_user_sessions(user_id, limit=1)
        return sessions[0] if sessions else None
    
    @staticmethod
    def _require_user(user_id):
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("必须提供已登录用户的 ID")
        return user_id

    def _owned(self, conn, session_id, user_id):
        self._require_user(user_id)
        row = conn.execute("SELECT 1 FROM chat_sessions WHERE session_id=? AND user_id=?",
                           (session_id, user_id)).fetchone()
        if row is None:
            raise PermissionError("会话不存在或无权访问")

    def load_state(self, session_id, user_id):
        conn = self._get_connection()
        try:
            conn.execute("BEGIN")
            self._owned(conn, session_id, user_id)
            row = conn.execute("SELECT state_json FROM conversation_states WHERE session_id=?", (session_id,)).fetchone()
            return json.loads(row[0]) if row else None
        finally:
            conn.close()

    def messages_to_streamlit_format(self, messages: List[ChatMessage]) -> List[Dict]:
        """将消息转换为 Streamlit 格式"""
        return [
            {
                "role": "user" if msg.message_type == "user" else "assistant",
                "content": msg.content
            }
            for msg in messages
        ]


_chat_history_manager = None


def get_chat_history_manager() -> ChatHistoryManager:
    """获取全局对话历史管理器实例"""
    global _chat_history_manager
    if _chat_history_manager is None:
        _chat_history_manager = ChatHistoryManager()
    return _chat_history_manager
