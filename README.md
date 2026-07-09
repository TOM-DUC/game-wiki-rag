<p align="center">
  <h1 align="center">🎮 游戏 Wiki RAG Agent</h1>
  <p align="center">带记忆的多轮游戏问答助手 · 以星露谷物语中文 Wiki 为示例</p>
  <p align="center">
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"></a>
    <img src="https://img.shields.io/badge/python-≥3.10-3776AB" alt="Python">
    <img src="https://img.shields.io/badge/status-active-brightgreen" alt="Status">
  </p>
</p>

---

## 📖 简介

**Game Wiki RAG Agent** 是一个以 [星露谷物语中文维基](https://zh.stardewvalleywiki.com/) 为数据源，构建本地知识库，提供**混合检索 + AI 自主多跳 + 板块逐级检索 + 对话式记忆与动态澄清**的多轮问答助手。

即使没有 LLM / GPU / 网络，也能通过离线确定性检索给出有质量的回答。

---

## ✨ 特性

| 特性 | 说明 |
|------|------|
| 🧠 **混合检索** | 稠密向量 (bge-m3) + 稀疏全文 (SQLite FTS5) + 图关系 + 表格检索四路并行 |
| 🔄 **多跳推理** | ReAct 式工具循环，LLM 自主选择检索动作，步数预算 + 时间预算早停 |
| 🗂️ **板块逐级检索** | 先判定板块（村民/鱼/作物…）→ 页面 → 章节 → 证据逐级收敛 |
| 💬 **对话记忆** | 带衰减的活跃实体记忆 + LLM 查询改写，追问自动联想上文 |
| 🔧 **纠错与澄清** | 中文同音字纠错（艾米莉/艾米丽）+ 歧义时动态追问确认 |
| 📉 **优雅降级** | 无 LLM / 无 GPU / 无网络时自动回退确定性检索，全链路可运行 |
| 🔬 **可观测** | tool_calls + 检索 trace 全写入日志，UI 包含 Debug 标签页；接入 **Langfuse** 全链路追踪（一次问答=一条 trace，含检索/工具/LLM token 用量）|
| 📊 **量化评测** | **deepeval** LLM-as-a-judge（faithfulness / answer relevancy / contextual relevancy 等）+ 离线关键词/意图基线，评分可回灌 Langfuse |
| 🚀 **加载锁** | 模型进程级单例 + 双重检查锁，杜绝重复加载 |

---

## 🏗️ 架构总览

```
┌─────────────────────────────────────────────────────┐
│                   Agent 编排层                        │
│     ReAct 循环 · 预算收敛 · 域约束提示 · 工具调用     │
└──────────┬──────────┬──────────┬────────────────────┘
           │          │          │
     ┌─────▼──┐ ┌─────▼──┐ ┌───▼──────┐
     │ 检索器  │ │ 记忆器  │ │   NLU    │
     │Hybrid   │ │Memory   │ │意图识别  │
     │板块逐级 │ │查询改写 │ │模糊纠错  │
     │高级策略 │ │实体衰减 │ │动态澄清  │
     └────┬────┘ └────────┘ └──────────┘
          │
    ┌─────┴──────────────┐
    │    存储层           │
    │ SQLite FTS5 (全文)  │
    │ ChromaDB (向量)     │
    │ NetworkX (图关系)   │
    └────────────────────┘
```

### 模块说明

| 包 | 职责 |
|----|------|
| `game_rag_builder` | Wiki 抓取 → HTML 解析 → 实体/图谱抽取 → 分块 → 索引构建 |
| `game_rag_storage` | SQLite(FTS5) + 向量库；板块/类目检索方法 |
| `game_rag_embeddings` | 嵌入后端（单例缓存 + 设备日志 + auto 规整） |
| `game_rag_retrieval` | 混合检索 + 板块逐级 + 高级策略(MQE/HyDE/MMR) + CRAG + 去重打包 |
| `game_rag_memory` | 会话记忆 + 对话式查询改写（MemoryResolver） |
| `game_rag_nlu` | 意图识别 / 模糊纠错 / 动态澄清 |
| `game_rag_common` | 计时、日志、LLM 配置 |
| `game_rag_agent` | 编排层 + agentic 多跳（预算收敛 + 域约束） |
| `game_rag_obs` | 可观测层：Langfuse 全链路追踪适配（缺失/未配置自动 no-op） |
| `game_rag_cli` | 命令行入口 `game-rag` |

---

## 🚀 快速开始

### 前置要求

- Python ≥ 3.10
- （可选）GPU + CUDA 以加速语义检索

### 1. 克隆 & 安装

```bash
git clone https://github.com/your-username/game-wiki-rag.git
cd game-wiki-rag
pip install -e .
```

安装可选依赖以获得完整功能：

```bash
# 全部功能（语义检索 + 向量库 + Web UI + LLM）
pip install -e ".[all]"

# 或按需安装
pip install -e ".[embeddings]"   # 语义检索（sentence-transformers + torch）
pip install -e ".[vector]"       # 向量库（chromadb）
pip install -e ".[ui]"           # Web UI（gradio）
pip install -e ".[llm]"          # LLM 客户端（openai）
```

### 2. 配置 LLM（可选）

```bash
# 复制环境变量模板
cp .env.example .env
```

编辑 `.env`，填入 DeepSeek / OpenAI 兼容的 API Key：

```env
DEEPSEEK_API_KEY=sk-your-key-here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
```

> API Key 也可写在 `configs/llm.yaml`（已加入 `.gitignore`，不会误提交）。留空即走离线确定性模式。

### 3. 运行冒烟测试

无需联网、GPU 或 API Key，验证基本功能：

```bash
python scripts/smoke_test.py
```

### 4. 构建知识库

```bash
game-rag build --config configs/stardew_zh.yaml
```

这会将星露谷 Wiki 页面抓取、解析、分块、建立索引。构建产物存放在 `data/kb/` 下。

### 5. 启动 UI

```bash
game-rag demo --kb data/kb/stardew_zh
```

浏览器打开 `http://localhost:7860` 即可对话。

---

## 📊 可观测与量化评测

### Langfuse 全链路追踪

安装并配置 key 后**自动开启**（未装或未配置则静默 no-op，主流程零感知）：

```bash
pip install -e ".[obs]"
# 在 .env 填入：
#   LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST
```

一次问答即形成一条 trace，自动嵌套成完整调用树：

```
agent.answer                （根：会话 session_id、最终答案、总耗时）
├─ retrieve                 （检索：命中页面、intent、context 规模）
├─ tool.search_kb / …       （每次 function-calling 工具调用的入参与观察）
└─ llm.chat_with_tools      （每次 LLM 调用：model、消息、输出、token 用量）
```

无需改业务代码：追踪注入在 LLM 客户端层（`game_rag_agent/llm.py`）、检索层
（`retriever.py`）、工具层（`tool_agent.py`）与编排层（`agent.py`），统一经
`game_rag_obs` 适配，异常与缺失依赖全部被吞掉，绝不影响问答。

### deepeval 量化质量分

用 LLM-as-a-judge 打出可对比的质量指标，**复用项目 DeepSeek key 当评判模型**
（无需额外 OpenAI key）：

```bash
pip install -e ".[eval]"

# 全量：真实多跳问答 + deepeval 指标
python evals/run_deepeval.py --kb data/kb/stardew_zh

# 仅检索侧指标（省 token）
python evals/run_deepeval.py --kb data/kb/stardew_zh --mode retriever

# 只跑离线确定性基线（无需任何 key / deepeval）
python evals/run_deepeval.py --kb data/kb/stardew_zh --baseline-only
```

指标覆盖检索侧（contextual relevancy / precision* / recall*）与生成侧
（answer relevancy / faithfulness），`*` 号项需数据集提供 `expected_output`，
缺省自动跳过；另附离线关键词命中率与意图准确率作零依赖基线。报告写入
`data/logs/deepeval_report.json`；若同时启用 Langfuse，每条用例的分数会
**回灌到对应问答 trace**，即可在看板「按 faithfulness 筛差样本 → 下钻看它的
检索与工具轨迹」。

> 旧的轻量评测 `evals/run_eval.py`（关键词命中率）保留，作为最快回归入口。

---

## 📁 目录结构

```
.
├── core/                          # 全部 game_rag_* 包（pip install -e . 后可 import）
│   ├── game_rag_builder/          # 构建流水线
│   ├── game_rag_storage/          # 存储层
│   ├── game_rag_embeddings/       # 嵌入后端
│   ├── game_rag_retrieval/        # 检索层
│   ├── game_rag_memory/           # 记忆层
│   ├── game_rag_nlu/              # NLU 层
│   ├── game_rag_common/           # 公共工具
│   ├── game_rag_agent/            # 编排层
│   └── game_rag_cli/              # CLI 入口
├── apps/
│   └── gradio_demo/               # Web UI（Gradio）
├── configs/                       # 配置文件
│   ├── llm.yaml.example           # LLM 配置模板
│   ├── stardew_zh.yaml            # 星露谷构建配置
│   └── example_mediawiki.yaml     # MediaWiki 通用配置示例
├── data/                          # 数据目录（全部可重新生成）
│   ├── kb/                        # 知识库（构建产物，不入库）
│   └── memory/                    # 会话记忆
├── docs/
│   └── TECHNIQUES.md              # 技术总结与问题对照表
├── scripts/
│   ├── smoke_test.py              # 离线冒烟测试
│   ├── build_kb.py                # 构建脚本
│   ├── run_demo.py                # 启动 UI
│   └── inspect_kb.py              # 知识库检查工具
├── .env.example                   # 环境变量模板
├── .gitignore
├── LICENSE
├── pyproject.toml
└── README.md
```

---

## ⚙️ 配置说明

### LLM 配置

配置文件 `configs/llm.yaml`（或环境变量）：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `api_key` | API 密钥（留空=离线模式） | — |
| `base_url` | API 端点 | `https://api.deepseek.com` |
| `model` | 模型名 | `deepseek-v4-flash` |
| `temperature` | 采样温度（低=贴近原文） | `0.2` |
| `max_tokens` | 单次回复上限 | `8192` |
| `max_agent_steps` | 多跳最大步数 | `12` |
| `time_budget_s` | 单轮检索时间预算 | `90` |

### 环境变量

| 变量 | 说明 |
|------|------|
| `DEEPSEEK_API_KEY` | DeepSeek API 密钥 |
| `DEEPSEEK_BASE_URL` | API 端点 |
| `DEEPSEEK_MODEL` | 模型名 |
| `EMBEDDING_MODEL` | 嵌入模型（默认 `BAAI/bge-m3`） |
| `RERANKER_MODEL` | 重排模型（默认 `BAAI/bge-reranker-v2-m3`） |
| `GAME_RAG_MODELS_DIR` | 本地模型缓存目录（跨平台） |

---

## 🛠️ 技术栈

### 检索技术

- **混合检索**：稠密向量 (bge-m3) + 稀疏全文 (SQLite FTS5) + 图关系 + 表格
- **RRF 融合**：倒数排名融合多路召回
- **板块逐级检索**：类目前缀匹配，防污染
- **Cross-Encoder 精排**：bge-reranker-v2-m3
- **多查询扩展 / RAG-Fusion**：一问→多查询→融合
- **HyDE**：假设文档嵌入，拉近语义差
- **MMR**：最大边界相关性，去冗余
- **CRAG**：正确/模糊/错误三级分级，错误则澄清

### Agentic

- **ReAct 工具循环**：8 种检索工具，LLM 自主决策
- **预算化多跳**：步数上限 + 墙钟时间 + 高效收敛
- **域约束提示**：游戏名贯穿系统提示，禁止跨游戏

### 记忆

- 带衰减的活跃实体记忆
- 对话式查询改写（LLM + 规则兜底）
- 指代/省略消解 + 季节约束跨轮继承

---

## 🤝 贡献

欢迎贡献！流程：

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交改动 (`git commit -m 'feat: add amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 创建 Pull Request

### 开发指南

```bash
# 安装开发依赖
pip install -e ".[all]"

# 运行冒烟测试
python scripts/smoke_test.py

# 检查代码
# （项目暂未配置 linter — 欢迎贡献！）
```

---

## 📄 许可证

本项目基于 MIT 协议开源 — 详见 [LICENSE](LICENSE) 文件。

---

## 🙏 致谢

- [星露谷物语中文维基](https://zh.stardewvalleywiki.com/) — 数据来源
- [LangChain](https://www.langchain.com/) / [LlamaIndex](https://www.llamaindex.ai/) — RAG 生态启发
- 所有贡献者
