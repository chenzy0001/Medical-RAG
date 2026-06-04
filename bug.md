# Bug: 查询流并行节点返回完整 state 导致 InvalidUpdateError

## 现象

网页 `http://localhost:8001/chat.html` 发起提问无响应，后端返回空 answer。

## 根因

LangGraph 中 `vector_search`、`hyde_search`、`kg_search`、`mcp_search` 四个节点**并行执行**。当搜索无结果时，节点执行 `return state` 返回了完整状态字典（含 `session_id`、`task_id` 等所有 key）。LangGraph 合并并行输出时发现多个节点对同一 key 写入，抛出 `InvalidUpdateError`，被 `run_query_graph` 的 try/except 吞掉，answer 为空。

## 修复

原则：**并行节点只返回自己负责的 key，禁止返回整个 state。**

### vector_search_node.py（3 处）

```python
# Before
if embedding_model is None or milvus_client is None:
    return state
if not embedding_result:
    return state
if not reps or not reps[0]:
    return state

# After
if embedding_model is None or milvus_client is None:
    return {"embedding_chunks": []}
if not embedding_result:
    return {"embedding_chunks": []}
if not reps or not reps[0]:
    return {"embedding_chunks": []}
```

### hyde_search_node.py（3 处）

```python
# Before
if not embedding_model or not milvus_client:
    return state
if not embedding_result:
    return state
if not reps or not reps[0]:
    return state

# After
if not embedding_model or not milvus_client:
    return {"hyde_embedding_chunks": []}
if not embedding_result:
    return {"hyde_embedding_chunks": []}
if not reps or not reps[0]:
    return {"hyde_embedding_chunks": []}
```

### mcp_search_node.py（1 处）

```python
# Before
if not mcp_result:
    return state

# After
if not mcp_result:
    return {"web_search_docs": []}
```

### main_graph.py（1 处）

```python
# Before
"multi_search": lambda x: x,   # 虚拟节点

# After
"multi_search": lambda x: {},   # 虚拟节点：纯分发，不修改状态
```

## 结果

修复后查询流正常执行，SSE 流式推送进度和答案均可到达前端。
