# Intelligent RAG Platform

基于 **DeepAgent + LlamaIndex + FastAPI** 的生产级智能 RAG 平台。

## 特性

- 🧠 **DeepAgent 编排** — LangChain `create_agent` 作为核心
- 📄 **LlamaIndex 文档管线** — 文档加载 → 分块 → 向量化 → ChromaDB
- 🔄 **重排序** — SentenceTransformerRerank 提升检索精度
- 🚦 **RAG Judge** — 小模型先判断是否需要 RAG，避免无谓检索
- 🔁 **重试中间件** — 指数退避重试，最大 3 次
- 🎛️ **自定义 base_url** — 所有模型支持自定义 API 端点
- ⚡ **FastAPI** — 异步高性能 API

## 快速启动

### 1. 安装依赖（使用 uv）

```bash
# 安装 uv（如未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 同步依赖
uv sync
```

### 2. 配置环境变量

```bash
export LLM_BASE_URL="https://your-api.com/v1"
export LLM_API_KEY="sk-xxx"
export LLM_MODEL="gpt-4o-mini"
export SMALL_LLM_MODEL="gpt-5-nano"
export EMBED_MODEL="text-embedding-3-small"
```

### 3. 启动服务

```bash
python -m app.main
# 或
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 4. API 调用

```bash
# 健康检查
curl http://localhost:8000/health

# 录入文档
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"file_paths": ["/path/to/doc.pdf"], "collection_name": "my-kb"}'

# 查询
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "文档里讲了什么？", "collection_name": "my-kb"}'
```

## 架构

```
FastAPI (/ingest, /query, /health)
    └── DeepAgent (create_agent)
        ├── Middleware: RetryMiddleware (指数退避)
        └── Tools:
            ├── rag_retrieve_and_answer
            │   └── RAG Judge → Retrieve → Rerank → Generate
            └── ingest_documents
                └── Load → Chunk → Embed → ChromaDB
```

## 配置项

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `LLM_BASE_URL` | openai | 大模型 API 端点 |
| `LLM_MODEL` | gpt-4o-mini | 大模型名 |
| `SMALL_LLM_MODEL` | gpt-5-nano | RAG 判断器小模型 |
| `EMBED_MODEL` | BAAI/bge-small-zh-v1.5 | 嵌入模型 |
| `RERANK_MODEL` | ms-marco-MiniLM-L6-v2 | 重排序模型 |
| `RAG_TOP_K` | 10 | 初始检索数量 |
| `RERANK_TOP_N` | 3 | 重排后保留数量 |
| `RETRY_MAX_ATTEMPTS` | 3 | 最大重试次数 |
