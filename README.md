```markdown
# 📄 PDF ReAct Agent — 智能私有知识库问答系统

一个基于 **ReAct** 范式 + **RAG** + **RRF 混合检索**的私有 PDF 知识库问答助手。支持本地向量库、多工具扩展（网络搜索、计算器、动态添加 PDF）、友好的 Web UI（Gradio），开箱即用。

---

## ✨ 功能特性

- ✅ **ReAct 推理框架**：思考-行动-观察循环，LLM 自主调用工具
- ✅ **混合检索 (RRF)**：向量检索（语义） + BM25（关键词）融合，提升召回准确性
- ✅ **多 PDF 管理**：动态添加新 PDF 到知识库，自动重建 BM25 索引
- ✅ **多文件分散回答**：检索结果强制跨文件分布，便于对比分析
- ✅ **丰富工具集**：
  - `SearchPDF` – 知识库检索
  - `WebSearch` – 实时信息（基于 DuckDuckGo）
  - `Calculator` – 数学计算
  - `AddPDF` – 动态添加 PDF
  - `KnowledgeBaseInfo` – 查询已入库文件列表和片段总数
- ✅ **Gradio Web 界面**：支持文件上传、对话历史、示例问题
- ✅ **命令行交互**：也可直接在终端运行对话
- ✅ **离线模型**：HuggingFace 多语言 Embedding（中文友好），无需外部 Embedding API
- ✅ **兼容 OpenAI API**：支持 DeepSeek / 中转站 / 本地模型（OpenAI 格式）

---

## 🧱 技术栈

| 组件 | 技术 |
|------|------|
| 大模型接入 | `langchain-openai` (兼容 OpenAI API) |
| 向量库 | FAISS |
| Embedding | `sentence-transformers` (paraphrase-multilingual-MiniLM-L12-v2) |
| 混合检索 | `rank-bm25` + 自定义 RRF |
| PDF 解析 | PyMuPDF (fitz) + pypdf 回退 |
| Web UI | Gradio |
| 网络搜索 | `duckduckgo-search` |
| 语言 | Python 3.9+ |

---

## 📦 安装与配置

### 1. 克隆项目

```bash
git clone https://github.com/lux-227/pdf-agent.git
cd pdf-agent
```

### 2. 创建虚拟环境（推荐）

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置 API Key

项目需要一个大模型 API（支持 OpenAI 格式）。以 **DeepSeek** 为例：

- 复制 `.env.example` 为 `.env`（如果没有 `.env.example`，手动创建）
```bash
cp .env.example .env   # 或直接创建
```

编辑 `.env` 文件，填入你的 API 密钥和 Base URL：

```ini
DEEPSEEK_API_KEY=your_api_key_here
DEEPSEEK_API_BASE=https://api.deepseek.com/v1
```

> 如果你的模型通过中转站提供 OpenAI 兼容接口，将 `DEEPSEEK_API_BASE` 改为中转站地址（如 `https://your-proxy.com/v1`），`model_name` 可后续在 `core/llm_client.py` 中修改。

### 5. 准备 PDF 文件

在项目根目录下创建 `pdfs/` 文件夹，放入你想要检索的 PDF 文件：

```bash
mkdir pdfs
# 将你的 PDF 文件复制到 pdfs/ 内
```

> 首次运行时会自动下载 HuggingFace Embedding 模型（约 1.2GB），请保持网络畅通。

---

## 🚀 运行

### 方式一：Gradio Web UI（推荐）

```bash
python app.py
```

访问 `http://localhost:7860` 使用界面。操作流程：
1. 上传 PDF（左侧 → 上传文件）
2. 点击「初始化 Agent」
3. 在右侧对话框提问

### 方式二：命令行交互

```bash
python core/agent.py   # 如果该文件包含入口
# 或者直接运行根目录下的 ReActAgent.py（根据你的项目结构调整）
```

---

## 🛠️ 项目结构

```
pdf-agent/
├── app.py                      # Gradio Web UI 入口
├── requirements.txt            # 依赖列表
├── .env                        # 环境变量（不提交 Git）
├── .gitignore                  # Git 忽略规则
├── core/                       # 核心模块
│   ├── __init__.py
│   ├── agent.py                # ReActAgent 主逻辑
│   ├── document_loader.py      # PDF 加载、同步、FAISS 路径配置
│   ├── vector_store.py         # FAISS 构建与加载
│   ├── tools.py                # 所有工具实现（SearchPDF, WebSearch, Calculator, AddPDF, KnowledgeBaseInfo）
│   └── llm_client.py           # 大模型客户端封装（ChatOpenAI）
├── REACT_PROMPT_TEMPLATE.py    # ReAct 提示模板
├── pdfs/                       # 存放 PDF 文件（不提交实际 PDF）
└── faiss_index/                # 向量库缓存目录（自动生成，不提交）
```

---

## 🔧 自定义配置

### 更换模型

编辑 `core/llm_client.py`，修改 `LlmClient` 初始化参数：

```python
llm_client = LlmClient(
    model_name="claude-3-sonnet-20240229",   # 改为你的模型名称
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_API_BASE")
)
```

### 调整检索参数

- 在 `core/agent.py` 的 `run_pdf_agent` 中，修改 `retriever = vector_db.as_retriever(search_kwargs={"k": 5})` 的 `k` 值（召回片段数）。
- 在 `core/tools.py` 的 `_search_pdf` 中，修改向量检索和 BM25 的候选数（目前为5），以及最终返回片段数（目前为3）。

### 添加新工具

在 `core/tools.py` 的 `ToolExecutor` 类中：
1. 定义新方法（接收字符串参数，返回字符串）
2. 在 `__init__` 中将方法添加到 `self.tools` 字典
3. 在 `getAvailableTools` 中添加描述

---

## 📝 使用示例

**问：** 这份报告的核心结论是什么？  
**答：** （Agent 调用 SearchPDF 检索并返回结论摘要）

**问：** 对比 26粤桥03 和 26粤桥04 这两份债券的发行规模。  
**答：** （Agent 分别检索两个文件，综合回答）

**问：** 我上传了多少个 PDF？  
**答：** （Agent 调用 KnowledgeBaseInfo 返回文件列表和数量）

**问：** 计算 15000 * 0.0825  
**答：** （Agent 调用 Calculator 返回 1237.5）

---

## ⚠️ 常见问题

### 1. 首次运行下载 HuggingFace 模型失败？

国内网络可设置镜像（代码中已默认 `HF_ENDPOINT = 'https://hf-mirror.com'`）。如果仍然超时，可手动下载模型放到 `~/.cache/huggingface/` 目录，或关闭代理后重试。

### 2. 向量库加载失败？

删除 `faiss_index/` 文件夹，重新运行 `app.py` 或 `core/agent.py` 会重建索引。

### 3. DeepSeek API 调用 404？

检查 `.env` 中的 `DEEPSEEK_API_BASE` 是否正确（应以 `/v1` 结尾），并确认 API Key 有效且账户有余额。

### 4. 添加 PDF 后无法检索？

`AddPDF` 会自动重建 BM25，但若向量库保存失败，可点击「初始化 Agent」重新加载。

---

## 📄 License

MIT License

---

## 🤝 贡献

欢迎提交 Issue 和 Pull Request。

---

## 📬 联系

项目作者：lux-227  
GitHub：https://github.com/lux-227/pdf-agent
```
