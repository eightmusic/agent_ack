# nanobot 项目架构详解

> 超轻量级个人 AI 助手框架 - ~4,000 行核心代码

---

## 目录

1. [项目概述](#1-项目概述)
2. [整体架构](#2-整体架构)
3. [消息总线 (Message Bus)](#3-消息总线-message-bus)
4. [Agent Loop (核心引擎)](#4-agent-loop-核心引擎)
5. [工具系统 (Tools)](#5-工具系统-tools)
6. [Skills System](#6-skills-system)
7. [Always Skills vs Skills Summary](#7-always-skills-vs-skills-summary)
8. [记忆系统 (Memory)](#8-记忆系统-memory)
9. [Providers (多 LLM 支持)](#9-providers-多-llm-支持)
10. [Channels (多渠道接入)](#10-channels-多渠道接入)

---

## 1. 项目概述

### 1.1 定位

- **超轻量级**: 核心代码仅 ~4,000 行，比 Clawdbot 小 99%
- **研究友好**: 代码清晰易读，易于理解和修改
- **多渠道接入**: 支持 10+ 主流通讯平台
- **多 LLM 支持**: 支持 OpenAI、Claude、DeepSeek 等多种模型

### 1.2 技术栈

| 类别 | 技术 |
|-----|------|
| 语言 | Python 3.11+ |
| 异步 | asyncio |
| LLM 封装 | litellm |
| 配置 | pydantic + pydantic-settings |
| CLI | typer |
| 日志 | loguru |

### 1.3 目录结构

```
nanobot/
├── agent/              # 核心 Agent   ├── loop.py         # Agent  逻辑
│循环引擎
│   ├── context.py      # 上下文构建
│   ├── memory.py       # 记忆系统
│   ├── skills.py       # 技能管理
│   ├── subagent.py     # 子 Agent 管理
│   └── tools/          # 内置工具集
│       ├── base.py     # Tool 基类
│       ├── registry.py # 工具注册表
│       ├── filesystem.py
│       ├── shell.py
│       ├── web.py
│       └── ...
├── bus/                # 消息总线
├── channels/           # 多渠道接入
├── providers/         # LLM 提供商
├── skills/           # 技能模块
├── session/          # 会话管理
└── config/          # 配置管理
```

---

## 2. 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                     Chat Channels (多渠道)                    │
│  Telegram | Discord | Slack | Feishu | WhatsApp | QQ |      │
│  Email | DingTalk | Matrix | MoChat                         │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Message Bus (消息总线)                     │
│         Inbound Queue  ←→  Agent Loop  ←→  Outbound Queue    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     Agent Loop (核心引擎)                     │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐          │
│  │  Context    │  │   LLM       │  │   Tools     │          │
│  │  Builder    │  │   Provider  │  │   Registry  │          │
│  └─────────────┘  └─────────────┘  └─────────────┘          │
│                     │                                        │
│         ┌───────────┴───────────────────────┐                │
│         ▼                                    ▼                │
│    Always Skills                     Skills Summary           │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Skills System (技能系统)                   │
│  memory | cron | weather | github | summarize | tmux | ...   │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. 消息总线 (Message Bus)

### 3.1 核心概念

Message Bus 是 nanobot 的核心解耦机制，将 **Channel（渠道）** 和 **Agent Core（核心）** 完全分离。

### 3.2 实现

```python
# nanobot/bus/queue.py

class MessageBus:
    def __init__(self):
        self.inbound: asyncio.Queue[InboundMessage] = asyncio.Queue()
        self.outbound: asyncio.Queue[OutboundMessage] = asyncio.Queue()
    
    async def publish_inbound(self, msg: InboundMessage):
        await self.inbound.put(msg)
    
    async def publish_outbound(self, msg: OutboundMessage):
        await self.outbound.put(msg)
```

### 3.3 设计优势

- **Channel 无关**: 新增渠道只需实现收发消息接口
- **异步处理**: 消息处理不阻塞
- **简单可靠**: 队列天然解耦生产者和消费者

---

## 4. Agent Loop (核心引擎)

### 4.1 ReAct 模式

Agent Loop 采用 ReAct (Reasoning + Acting) 模式：

```
while iteration < max_iterations:
    1. 调用 LLM
    2. 如果有 tool_calls，执行工具
    3. 如果没有 tool_calls，返回结果
```

### 4.2 核心代码

```python
# nanobot/agent/loop.py

class AgentLoop:
    async def _run_agent_loop(self, initial_messages, on_progress):
        messages = initial_messages
        iteration = 0
        
        while iteration < self.max_iterations:
            iteration += 1
            
            # 1. 调用 LLM
            response = await self.provider.chat(
                messages=messages,
                tools=self.tools.get_definitions(),
            )
            
            # 2. 如果有 tool calls，执行工具
            if response.has_tool_calls:
                for tool_call in response.tool_calls:
                    result = await self.tools.execute(tool_call.name, args)
                    messages = self.context.add_tool_result(...)
            
            # 3. 如果没有 tool calls，返回结果
            else:
                final_content = response.content
                break
        
        return final_content, tools_used, messages
```

### 4.3 参数

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `max_iterations` | 40 | 最大工具调用轮次 |
| `temperature` | 0.1 | 生成温度 |
| `max_tokens` | 4096 | 最大生成 token |
| `memory_window` | 100 | 记忆窗口大小 |

---

## 5. 工具系统 (Tools)

### 5.1 Tool 基类

```python
# nanobot/agent/tools/base.py

class Tool(ABC):
    @property
    @abstractmethod
    def name(self) -> str:          # 工具唯一标识
    
    @property
    @abstractmethod
    def description(self) -> str:    # 工具描述（给 LLM）
    
    @property
    @abstractmethod
    def parameters(self) -> dict:    # JSON Schema 参数定义
    
    @abstractmethod
    async def execute(self, **kwargs) -> str:  # 执行逻辑
```

### 5.2 内置工具

| 工具 | 功能 | 为什么需要 |
|-----|------|----------|
| `read_file` | 读取文件 | Agent 核心能力 |
| `write_file` | 写入文件 | Agent 核心能力 |
| `edit_file` | 编辑文件 | 精准修改，智能提示 |
| `list_dir` | 列出目录 | 探索文件结构 |
| `exec` | 执行 Shell | 扩展能力边界 |
| `web_search` | 搜索网页 | 实时信息 |
| `web_fetch` | 抓取网页 | 内容提取 |
| `message` | 发送消息 | 主动通知 |
| `spawn` | 派生子 Agent | 并发处理 |
| `cron` | 定时任务 | 主动助手能力 |

### 5.3 为什么不用 exec 替代文件系统工具？

| 维度 | exec 方案 | 专用工具 |
|-----|----------|---------|
| 安全性 | 黑名单被动防御 | 白名单主动限制 |
| 输出稳定性 | 依赖系统命令 | 固定格式 |
| 功能丰富度 | 基本操作 | 智能错误处理 |
| 跨平台 | 需要适配 | 内部处理 |

### 5.4 安全机制

**ExecTool 黑名单**:
```python
deny_patterns = [
    r"\brm\s+-[rf]{1,2}\b",      # rm -rf
    r"\bdel\s+/[fq]\b",          # del /f
    r"\bformat\b",               # format
    r"\bshutdown|reboot\b",      # 关机重启
]
```

---

## 6. Skills System

### 6.1 Skill 格式

```
skill-name/
├── SKILL.md           # 必需：Skill 定义
├── scripts/           # 可选：可执行脚本
├── references/        # 可选：参考文档
└── assets/           # 可选：资源文件
```

### 6.2 SKILL.md 结构

```markdown
---
name: skill-name           # Skill 名称
description: 描述...        # 触发描述
always: true               # 是否默认加载
metadata: {"nanobot": {...}}  # 额外元数据
---

# Skill 主体内容
```

### 6.3 metadata 字段

```yaml
metadata: {"nanobot": {
  "emoji": "🌤️",              # 显示图标
  "requires": {               # 依赖检查
    "bins": ["curl", "gh"],   # 命令行工具
    "env": ["API_KEY"]        # 环境变量
  },
  "os": ["darwin", "linux"],  # 操作系统限制
}}
```

### 6.4 内置 Skills

| Skill | 功能 | 依赖 |
|-----|------|------|
| `memory` | 两层记忆系统 | 无 |
| `cron` | 定时任务 | 无 |
| `weather` | 天气查询 | curl |
| `summarize` | 文本摘要 | summarize CLI |
| `github` | GitHub 操作 | gh CLI |
| `tmux` | 终端会话 | tmux |
| `clawhub` | 技能市场 | npx |
| `skill-creator` | 技能创建 | 无 |

### 6.5 SkillsLoader 核心方法

```python
class SkillsLoader:
    def list_skills(self) -> list[dict]:
        """列出所有可用 skills"""
    
    def load_skill(self, name: str) -> str:
        """加载单个 skill 内容"""
    
    def load_skills_for_context(self, names: list[str]) -> str:
        """加载多个 skills 到上下文"""
    
    def build_skills_summary(self) -> str:
        """构建 XML 格式的 skills 摘要"""
    
    def get_always_skills(self) -> list[str]:
        """获取默认加载的 skills"""
```

---

## 7. Always Skills vs Skills Summary

### 7.1 加载方式对比

| 类型 | 加载内容 | 位置 | 触发方式 |
|-----|---------|------|---------|
| **Always Skills** | 完整 SKILL.md 主体 | System Prompt | 自动加载 |
| **Skills Summary** | name + description + location | System Prompt | Agent 主动读取 |

### 7.2 System Prompt 构建

```python
def build_system_prompt(self):
    parts = []
    
    # 1. Identity
    parts.append(self._get_identity())
    
    # 2. Bootstrap Files
    parts.append(self._load_bootstrap_files())
    
    # 3. Memory
    parts.append(self.memory.get_memory_context())
    
    # 4. Always Skills (完整内容)
    always_skills = self.skills.get_always_skills()
    always_content = self.skills.load_skills_for_context(always_skills)
    parts.append(f"# Active Skills\n\n{always_content}")
    
    # 5. Skills Summary (只有摘要)
    skills_summary = self.skills.build_skills_summary()
    parts.append(f"# Skills\n\n{skills_summary}")
```

### 7.3 Skills Summary XML 格式

```xml
<skills>
  <skill available="true">
    <name>weather</name>
    <description>Get current weather and forecasts (no API key required).</description>
    <location>/path/to/weather/SKILL.md</location>
  </skill>
  <skill available="false">
    <name>github</name>
    <description>Interact with GitHub using the gh CLI.</description>
    <requires>CLI: gh</requires>
  </skill>
</skills>
```

### 7.4 设计权衡

| 模式 | 核心理念 | 代价 | 收益 |
|-----|---------|------|------|
| **Always** | "预加载" | Token 占用 | 零延迟、可靠 |
| **Summary** | "按需加载" | 额外调用 | 轻量、可扩展 |

### 7.5 选择标准

- **核心/高频能力** → Always (如 memory)
- **专业/低频能力** → Summary (如 weather, github)

---

## 8. 记忆系统 (Memory)

### 8.1 两层记忆结构

```
Layer 1: MEMORY.md (长期记忆)
  - 用户偏好、项目上下文、关系
  - 始终加载到 system prompt
  - Agent 可直接读取

Layer 2: HISTORY.md (历史日志)
  - 追加写入的会话摘要
  - 不加载到 context
  - 用 grep 搜索
```

### 8.2 存储结构

```
~/.nanobot/workspace/
├── memory/
│   ├── MEMORY.md    # 长期记忆
│   └── HISTORY.md   # 历史日志
├── sessions/        # 会话历史 (JSONL)
└── skills/         # 用户自定义 skills
```

### 8.3 自动汇总机制

**触发条件**:
- `unconsolidated >= memory_window` (默认 100 条消息)

**汇总流程**:
```
1. 提取待汇总消息: session.messages[last_consolidated:-keep_count]
2. 调用 LLM，带 save_memory 工具
3. LLM 生成:
   - history_entry → 追加到 HISTORY.md
   - memory_update → 写入 MEMORY.md
4. 更新 last_consolidated 指针
```

### 8.4 save_memory 工具

```python
_SAVE_MEMORY_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "parameters": {
                "properties": {
                    "history_entry": {
                        "type": "string",
                        "description": "2-5 句子摘要，以 [YYYY-MM-DD HH:MM] 开头"
                    },
                    "memory_update": {
                        "type": "string",
                        "description": "更新后的长期记忆，包含所有旧事实加新事实"
                    }
                },
                "required": ["history_entry", "memory_update"]
            }
        }
    }
]
```

### 8.5 手动触发

**/new 命令**:
- 汇总当前所有未汇总消息
- 清空会话，开始新会话

---

## 9. Providers (多 LLM 支持)

### 9.1 Provider 注册机制

```python
# nanobot/providers/registry.py

ProviderSpec(
    name="openrouter",           # 配置字段名
    keywords=("openrouter",),    # 模型名关键词
    env_key="OPENROUTER_API_KEY",
    litellm_prefix="openrouter", # claude-3 → openrouter/claude-3
    is_gateway=True,             # 网关
    detect_by_key_prefix="sk-or-",  # 通过 API key 识别
)
```

### 9.2 支持的 Provider

| 类型 | Provider |
|-----|---------|
| 网关 | OpenRouter, AiHubMix |
| 直接 | OpenAI, Anthropic, DeepSeek, Moonshot, MiniMax |
| 国内 | 百度 (文心), 阿里 (通义), 腾讯 (混元), 火山引擎 |
| 本地 | vLLM, Ollama |
| OAuth | OpenAI Codex |

### 9.3 LiteLLM 集成

- 使用 `litellm` 库统一接口
- 添加新 Provider 只需添加 `ProviderSpec`

---

## 10. Channels (多渠道接入)

### 10.1 支持的渠道

| Channel | 特点 |
|---------|------|
| Telegram | Bot Token + User ID 白名单 |
| Discord | Message Content Intent |
| Slack | Bot Token + App-Level Token |
| Feishu | App ID + Secret，支持文件 |
| WhatsApp | QR 码登录 |
| QQ | App ID + Secret |
| Email | IMAP/SMTP |
| DingTalk | App Key + Secret |
| Matrix | E2EE 支持 |
| MoChat | Claw Token |

### 10.2 Channel 接口

每个 Channel 需要实现：
- `InboundMessage` → 接收用户消息
- `OutboundMessage` → 发送回复

---

## 设计哲学总结

### 核心原则

1. **轻量**: ~4,000 行代码实现完整 Agent 能力
2. **解耦**: Message Bus 让渠道和核心逻辑分离
3. **可扩展**: Skills + MCP 支持无限扩展
4. **安全**: 多层安全机制保护系统

### 渐进式披露

```
Level 1: Metadata (name + description)    ~100 字
    ↓
Level 2: SKILL.md body                    ~5000 字
    ↓
Level 3: References + Scripts              无限
```

### 记忆机制

- **热的** (MEMORY): 始终加载
- **冷的** (HISTORY): 用 grep 搜索
- **自动**: LLM 帮你提炼

---

*文档生成时间: 2026-02-28*
*来源: nanobot 项目代码分析*
