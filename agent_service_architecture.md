# 基于 Skills 的 Agent 服务化架构

## 核心设计哲学

**"Skills 即接口"** - 每个 skill 是一个自包含的能力单元，通过声明式配置暴露给 agent。

## 架构概览

```
┌─────────────────────────────────────────────────────────────┐
│                     API Gateway (FastAPI)                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐        │
│  │  /chat       │  │  /skills     │  │  /sessions   │        │
│  │  对话接口     │  │  技能管理     │  │  会话管理     │        │
│  └──────────────┘  └──────────────┘  └──────────────┘        │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                    Agent Service Layer                       │
│         ┌────────────────────────────────────┐               │
│         │        Agent Orchestrator          │               │
│         │   (对话管理、上下文、技能路由)        │               │
│         └────────────────────────────────────┘               │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                      Skills Registry                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐         │
│  │  Skill A │ │  Skill B │ │  Skill C │ │ Skill... │         │
│  │(数据库)   │ │(文件操作) │ │(外部API) │ │         │         │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘         │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                    Provider Layer                            │
│         OpenAI / Claude / DeepSeek / 本地模型                │
└─────────────────────────────────────────────────────────────┘
```

## Skills 系统设计

### Skill 结构

```python
# skills/search_database/skill.yaml
name: search_database
description: 搜索公司内部数据库
category: data  # data | action | integration | utility
version: 1.0.0
author: team-data

# 输入参数定义 (JSON Schema)
parameters:
  type: object
  properties:
    query:
      type: string
      description: 搜索关键词
    table:
      type: string
      enum: [users, orders, products]
      description: 要搜索的表
    limit:
      type: integer
      default: 10
      maximum: 100
  required: [query, table]

# 执行配置
execution:
  type: python  # python | http | shell
  handler: skill.py:handler  # 入口函数
  timeout: 30  # 秒
  
# 权限控制
permissions:
  rbac: [data_reader]  # 需要的角色
  rate_limit: 100/hour  # 频率限制

# 依赖
dependencies:
  python_packages: [sqlalchemy, pymysql]
  env_vars: [DB_HOST, DB_PASSWORD]
```

```python
# skills/search_database/skill.py
from typing import Any
from agent.skills import SkillContext

async def handler(params: dict[str, Any], context: SkillContext) -> dict[str, Any]:
    """
    Skill 处理函数
    
    Args:
        params: 经过 schema 验证的参数
        context: 运行时上下文（用户信息、session、trace_id 等）
    
    Returns:
        执行结果，自动序列化为 JSON
    """
    query = params["query"]
    table = params["table"]
    limit = params.get("limit", 10)
    
    # 获取数据库连接（由框架注入）
    db = context.get_resource("database")
    
    # 执行查询
    results = await db.search(table, query, limit)
    
    return {
        "success": True,
        "count": len(results),
        "data": results,
        "metadata": {
            "query": query,
            "executed_at": context.timestamp
        }
    }
```

### Skill 类型对比

| 类型 | 适用场景 | 执行方式 | 示例 |
|------|---------|---------|------|
| **Python** | 复杂业务逻辑 | 本地函数 | 数据库查询、数据分析 |
| **HTTP** | 调用外部服务 | HTTP 请求 | 第三方 API、微服务 |
| **Shell** | 系统操作 | 子进程 | 文件处理、脚本执行 |
| **Composite** | 组合多个技能 | 编排执行 | 审批流程、数据处理链 |

## HTTP API 设计

### 1. 对话接口

```http
POST /api/v1/chat
Content-Type: application/json
X-API-Key: your-api-key

{
  "session_id": "user_123_session_456",  // 可选，不传则创建新会话
  "message": "查询昨天的订单数据",
  "context": {
    "user_id": "user_123",
    "department": "sales",
    "skills": ["search_orders", "generate_report"]  // 限制可用技能
  },
  "stream": false  // 是否流式返回
}
```

响应：
```json
{
  "session_id": "user_123_session_456",
  "message_id": "msg_789",
  "content": "昨天共有 42 笔订单，总金额 ¥125,800...",
  "skills_used": [
    {
      "name": "search_orders",
      "input": {"date": "2026-02-05"},
      "output": {"count": 42, "total": 125800},
      "latency_ms": 145
    }
  ],
  "tokens": {
    "prompt": 1024,
    "completion": 256,
    "total": 1280
  },
  "latency_ms": 2345
}
```

### 2. 流式对话

```http
POST /api/v1/chat/stream
Content-Type: application/json

{
  "session_id": "user_123_session_456",
  "message": "分析这个月的销售趋势"
}
```

SSE 响应流：
```
event: thinking
data: {"step": "planning", "content": "正在规划分析步骤..."}

event: skill_call
data: {"skill": "query_sales", "input": {"month": "2026-02"}}

event: skill_result
data: {"skill": "query_sales", "output": {...}}

event: content
data: {"chunk": "根据数据分析，本月销售额比上个月增长了 15%..."}

event: done
data: {"message_id": "msg_790", "skills_used": [...]}
```

### 3. 技能管理接口

```http
# 列出所有可用技能
GET /api/v1/skills

# 获取技能详情
GET /api/v1/skills/{skill_name}

# 热加载技能（开发模式）
POST /api/v1/skills/{skill_name}/reload

# 测试技能
POST /api/v1/skills/{skill_name}/test
{
  "input": {"query": "test", "table": "users"}
}
```

### 4. Session 管理

```http
# 创建会话
POST /api/v1/sessions
{
  "user_id": "user_123",
  "metadata": {"department": "sales"}
}

# 获取会话历史
GET /api/v1/sessions/{session_id}/history

# 删除会话
DELETE /api/v1/sessions/{session_id}
```

## 核心代码实现

```python
# agent/core.py
from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import asyncio
from typing import AsyncGenerator
import json

from agent.skills import SkillsRegistry
from agent.providers import LLMProvider
from agent.sessions import SessionManager
from agent.context import AgentContext

app = FastAPI(title="Company Agent API")
security = HTTPBearer()

class AgentService:
    def __init__(self):
        self.skills = SkillsRegistry()
        self.provider = LLMProvider.from_config()
        self.sessions = SessionManager()
        
    async def chat(
        self,
        session_id: str | None,
        message: str,
        user_context: dict,
        stream: bool = False
    ) -> dict | AsyncGenerator:
        # 获取或创建会话
        session = self.sessions.get_or_create(
            session_id=session_id,
            user_id=user_context["user_id"]
        )
        
        # 构建 agent 上下文
        context = AgentContext(
            session=session,
            user=user_context,
            available_skills=self.skills.list_for_user(user_context)
        )
        
        # Agent Loop
        messages = self._build_messages(context, message)
        
        if stream:
            return self._chat_stream(messages, context)
        else:
            return await self._chat_sync(messages, context)
    
    async def _chat_sync(self, messages: list, context: AgentContext) -> dict:
        """非流式对话"""
        max_iterations = 10
        iteration = 0
        skill_calls = []
        
        while iteration < max_iterations:
            iteration += 1
            
            # 调用 LLM
            response = await self.provider.chat(
                messages=messages,
                tools=context.available_tools_schema,
                model="gpt-4"
            )
            
            if response.has_tool_calls:
                # 执行技能调用
                messages.append(response.message)
                
                for tool_call in response.tool_calls:
                    # 权限检查
                    if not self._check_permission(
                        tool_call.name, 
                        context.user
                    ):
                        result = {"error": "Permission denied"}
                    else:
                        # 执行 skill
                        result = await self.skills.execute(
                            name=tool_call.name,
                            params=tool_call.arguments,
                            context=context
                        )
                    
                    skill_calls.append({
                        "name": tool_call.name,
                        "input": tool_call.arguments,
                        "output": result,
                        "latency_ms": result.get("_latency_ms", 0)
                    })
                    
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result, ensure_ascii=False)
                    })
            else:
                # 最终回复
                session.add_message("user", message)
                session.add_message("assistant", response.content)
                
                return {
                    "session_id": context.session.id,
                    "content": response.content,
                    "skills_used": skill_calls,
                    "tokens": response.usage,
                    "latency_ms": response.latency_ms
                }
        
        raise HTTPException(500, "Max iterations exceeded")
    
    async def _chat_stream(self, messages: list, context: AgentContext) -> AsyncGenerator:
        """流式对话"""
        # 实现 SSE 流...
        pass
    
    def _check_permission(self, skill_name: str, user: dict) -> bool:
        """检查用户是否有权限调用技能"""
        skill = self.skills.get(skill_name)
        if not skill:
            return False
        
        required_roles = skill.config.get("permissions", {}).get("rbac", [])
        user_roles = user.get("roles", [])
        
        return any(role in user_roles for role in required_roles)

# 初始化服务
agent_service = AgentService()

@app.post("/api/v1/chat")
async def chat_endpoint(request: ChatRequest):
    """对话接口"""
    result = await agent_service.chat(
        session_id=request.session_id,
        message=request.message,
        user_context=request.context,
        stream=request.stream
    )
    
    if request.stream:
        return StreamingResponse(result, media_type="text/event-stream")
    
    return result
```

## Skills Registry 实现

```python
# agent/skills/registry.py
import importlib.util
import yaml
from pathlib import Path
from typing import Callable, Any
import asyncio

class Skill:
    """技能封装"""
    
    def __init__(self, skill_path: Path):
        self.path = skill_path
        self.config = self._load_config()
        self._handler: Callable | None = None
        self._load_handler()
    
    def _load_config(self) -> dict:
        config_file = self.path / "skill.yaml"
        with open(config_file) as f:
            return yaml.safe_load(f)
    
    def _load_handler(self):
        """动态加载 handler"""
        exec_config = self.config["execution"]
        
        if exec_config["type"] == "python":
            module_path, func_name = exec_config["handler"].split(":")
            module_file = self.path / module_path
            
            spec = importlib.util.spec_from_file_location(
                f"skill_{self.name}", module_file
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            self._handler = getattr(module, func_name)
        
        elif exec_config["type"] == "http":
            self._handler = self._create_http_handler(exec_config)
    
    async def execute(self, params: dict, context: Any) -> dict:
        """执行技能"""
        import time
        start = time.time()
        
        try:
            if asyncio.iscoroutinefunction(self._handler):
                result = await self._handler(params, context)
            else:
                result = self._handler(params, context)
            
            result["_latency_ms"] = int((time.time() - start) * 1000)
            result["_success"] = True
            return result
            
        except Exception as e:
            return {
                "_success": False,
                "_error": str(e),
                "_latency_ms": int((time.time() - start) * 1000)
            }
    
    @property
    def name(self) -> str:
        return self.config["name"]
    
    @property
    def description(self) -> str:
        return self.config["description"]
    
    def to_openai_schema(self) -> dict:
        """转换为 OpenAI function schema"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.config["parameters"]
            }
        }


class SkillsRegistry:
    """技能注册表"""
    
    def __init__(self, skills_dir: Path = Path("./skills")):
        self.skills_dir = skills_dir
        self._skills: dict[str, Skill] = {}
        self._load_all()
    
    def _load_all(self):
        """加载所有技能"""
        for skill_dir in self.skills_dir.iterdir():
            if skill_dir.is_dir() and (skill_dir / "skill.yaml").exists():
                try:
                    skill = Skill(skill_dir)
                    self._skills[skill.name] = skill
                    print(f"✓ Loaded skill: {skill.name}")
                except Exception as e:
                    print(f"✗ Failed to load skill {skill_dir.name}: {e}")
    
    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)
    
    def list_for_user(self, user_context: dict) -> list[Skill]:
        """根据用户上下文过滤可用技能"""
        user_roles = user_context.get("roles", [])
        
        available = []
        for skill in self._skills.values():
            required = skill.config.get("permissions", {}).get("rbac", [])
            if not required or any(r in user_roles for r in required):
                available.append(skill)
        
        return available
    
    async def execute(self, name: str, params: dict, context: Any) -> dict:
        skill = self.get(name)
        if not skill:
            raise ValueError(f"Skill not found: {name}")
        return await skill.execute(params, context)
    
    def reload(self, name: str):
        """热重载技能"""
        skill_dir = self.skills_dir / name
        if skill_dir.exists():
            self._skills[name] = Skill(skill_dir)
```

## 部署架构

```yaml
# docker-compose.yml
version: '3.8'

services:
  agent-api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - DB_HOST=postgres
      - REDIS_HOST=redis
    volumes:
      - ./skills:/app/skills:ro  # 挂载 skills 目录
      - ./config:/app/config:ro
    depends_on:
      - redis
      - postgres
    deploy:
      replicas: 2  # 多实例部署

  redis:
    image: redis:7-alpine
    volumes:
      - redis_data:/data

  postgres:
    image: postgres:15
    environment:
      POSTGRES_DB: agent
      POSTGRES_USER: agent
      POSTGRES_PASSWORD: ${DB_PASSWORD}
    volumes:
      - postgres_data:/var/lib/postgresql/data

volumes:
  redis_data:
  postgres_data:
```

## 与 nanobot 的对比

| 特性 | nanobot | 推荐方案 |
|------|---------|----------|
| 定位 | 个人助理 | 企业服务 |
| Skills | Markdown 文档 | YAML + Python 代码 |
| API | 无 | RESTful + SSE |
| 权限 | 无 | RBAC |
| 部署 | 单进程 | 容器化、多实例 |
| Session | 文件存储 | Redis/Database |
| 监控 | 无 | Prometheus + Grafana |

## 迁移路径

如果已经在使用 nanobot：

1. **短期**：在 nanobot 外封装 FastAPI 服务层
2. **中期**：逐步将 SKILL.md 迁移为 YAML + Python
3. **长期**：完全替换为核心服务

需要我提供完整的项目模板代码吗？或者深入某个特定部分（如权限系统、流式响应）？