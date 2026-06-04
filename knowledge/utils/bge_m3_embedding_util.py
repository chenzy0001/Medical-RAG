"""
BGE-M3 远程 Embedding 工具模块

通过 CoreSub OpenAI 兼容 API 调用 BGE-M3 模型生成向量嵌入。
保留与原本地 BGEM3EmbeddingFunction 相同的接口。
"""

import os
import logging
import hashlib
import re
from typing import Optional, List, Dict, Any
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

_embedding_client: Optional["RemoteBgeM3Embedding"] = None


class RemoteBgeM3Embedding:
    """通过 CoreSub 远程 API 调用 BGE-M3 的嵌入模型包装器。"""

    def __init__(self) -> None:
        api_base = os.getenv("BGE_API_BASE", "")
        api_key = os.getenv("BGE_API_KEY", "")
        self._model = os.getenv("BGE_EMBEDDING_MODEL", "bge-m3")
        self._dim = int(os.getenv("EMBEDDING_DIM", "1024"))

        if not api_base or not api_key:
            raise ValueError("BGE_API_BASE 或 BGE_API_KEY 未配置")

        self._client = OpenAI(base_url=api_base, api_key=api_key)

    def encode_documents(
        self, documents: List[str], batch_size: int = 32
    ) -> Dict[str, Any]:
        """
        为文档列表生成 dense + sparse 向量，接口兼容原 BGEM3EmbeddingFunction。

        Args:
            documents: 文本列表
            batch_size: 每次请求的批次大小

        Returns:
            {"dense": List[np.ndarray], "sparse": csr_matrix}
        """
        all_dense: List[np.ndarray] = []

        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            response = self._client.embeddings.create(
                model=self._model,
                input=batch,
            )
            for item in response.data:
                all_dense.append(np.array(item.embedding, dtype=np.float32))

        # 远程 API 不支持 sparse 向量，使用简单 token-hash 稀疏表示
        sparse_matrix = self._build_sparse_vectors(documents)

        return {"dense": all_dense, "sparse": sparse_matrix}

    def _build_sparse_vectors(self, documents: List[str]) -> csr_matrix:
        """
        基于文本 token 的哈希生成稀疏向量（BM25 风格的近似）。
        维度空间映射到 [0, 30000) 范围，模拟 BGE-M3 的稀疏词汇表。
        """
        vocab_size = 30000
        rows, cols, data = [], [], []

        for row_idx, text in enumerate(documents):
            tokens = self._tokenize(text)
            token_freq = Counter(tokens)

            for token, freq in token_freq.items():
                token_id = int(hashlib.md5(token.encode()).hexdigest(), 16) % vocab_size
                weight = 1.0 + np.log(freq) if freq > 0 else 1.0
                rows.append(row_idx)
                cols.append(token_id)
                data.append(weight)

        if not rows:
            return csr_matrix((len(documents), vocab_size))

        return csr_matrix(
            (data, (rows, cols)), shape=(len(documents), vocab_size)
        )

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """中文 + 英文混合分词：中文按字，英文按词。"""
        tokens: List[str] = []
        # 英文单词
        tokens.extend(re.findall(r"[a-zA-Z]+", text.lower()))
        # 中文字符
        tokens.extend(re.findall(r"[一-鿿]", text))
        # 数字
        tokens.extend(re.findall(r"\d+", text))
        return tokens


def get_beg_m3_embedding_model() -> Optional[RemoteBgeM3Embedding]:
    """获取远程 BGE-M3 嵌入模型单例。"""
    global _embedding_client
    if _embedding_client is not None:
        return _embedding_client
    try:
        _embedding_client = RemoteBgeM3Embedding()
        logger.info("远程 BGE-M3 嵌入模型初始化成功")
    except Exception as e:
        logger.error(f"初始化远程 BGE-M3 嵌入模型失败: {e}", exc_info=True)
        return None
    return _embedding_client


def generate_hybrid_embeddings(
    embedding_model: RemoteBgeM3Embedding, embedding_documents: List[str]
) -> Optional[Dict[str, Any]]:
    """
    为文本生成混合向量嵌入（dense + sparse），接口与原版一致。
    """
    try:
        embedding_result = embedding_model.encode_documents(embedding_documents)

        processed_sparse_result: List[Dict[int, float]] = []
        for index in range(len(embedding_documents)):
            csr_array = embedding_result["sparse"]
            ind_ptr = csr_array.indptr
            start_ind_ptr = ind_ptr[index]
            end_ind_ptr = ind_ptr[index + 1]
            token_id = csr_array.indices[start_ind_ptr:end_ind_ptr].tolist()
            weight = csr_array.data[start_ind_ptr:end_ind_ptr].tolist()
            sparse_vector = dict(zip(token_id, weight))
            processed_sparse_result.append(sparse_vector)

        return {
            "dense": [den.tolist() for den in embedding_result["dense"]],
            "sparse": processed_sparse_result,
        }
    except Exception as e:
        logger.error(f"生成混合嵌入失败: {e}", exc_info=True)
        return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    model = get_beg_m3_embedding_model()
    if model:
        result = generate_hybrid_embeddings(model, ["我是中国人", "我喜欢自由"])
        print(result)
