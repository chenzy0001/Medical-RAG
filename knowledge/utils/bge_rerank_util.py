"""
BGE Reranker 远程 API 工具模块

通过 CoreSub OpenAI 兼容 API 调用 BGE-Reranker 模型。
保留与原本地 FlagReranker 相同的 compute_score 接口。
"""

import os
import logging
from typing import Optional, List, Union

import httpx
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

_reranker_model: Optional["RemoteBgeReranker"] = None


class RemoteBgeReranker:
    """通过 CoreSub 远程 API 调用 BGE Reranker 的包装器。"""

    def __init__(self) -> None:
        self._api_base = os.getenv("BGE_API_BASE", "").rstrip("/")
        self._api_key = os.getenv("BGE_API_KEY", "")
        self._model = os.getenv("BGE_RERANKER_MODEL", "bge-reranker-v2-m3")

        if not self._api_base or not self._api_key:
            raise ValueError("BGE_API_BASE 或 BGE_API_KEY 未配置")

    def compute_score(
        self,
        sentence_pairs: List[tuple],
        batch_size: int = 32,
    ) -> Union[List[float], float]:
        """
        计算句子对的相关性分数，接口兼容原 FlagReranker.compute_score。

        Args:
            sentence_pairs: [(query, document), ...] 列表
            batch_size: 每次请求的批次大小

        Returns:
            多对时返回 List[float]，单对时返回 float
        """
        single = False
        if len(sentence_pairs) == 1:
            single = True

        all_scores: List[float] = []

        for i in range(0, len(sentence_pairs), batch_size):
            batch = sentence_pairs[i : i + batch_size]
            batch_scores = self._batch_compute(batch)
            all_scores.extend(batch_scores)

        return all_scores[0] if single else all_scores

    def _batch_compute(self, pairs: List[tuple]) -> List[float]:
        """调用远程 rerank API 计算一个批次的分数。"""
        url = f"{self._api_base}/rerank"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

        documents = [doc for _, doc in pairs]
        query = pairs[0][0]

        payload = {
            "model": self._model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
        }

        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                result = response.json()

            # 结果按原始顺序排列（通过 index 字段还原）
            scores = [0.0] * len(pairs)
            for item in result.get("results", []):
                idx = item.get("index", 0)
                scores[idx] = item.get("relevance_score", 0.0)

            return scores
        except httpx.HTTPStatusError as e:
            logger.error(f"Rerank API 调用失败 (HTTP {e.response.status_code}): {e}")
            return [0.0] * len(pairs)
        except Exception as e:
            logger.error(f"Rerank API 调用异常: {e}", exc_info=True)
            return [0.0] * len(pairs)


def get_reranker_model() -> Optional[RemoteBgeReranker]:
    """获取远程 Reranker 模型单例。"""
    global _reranker_model
    if _reranker_model is not None:
        return _reranker_model
    try:
        _reranker_model = RemoteBgeReranker()
        logger.info("远程 BGE Reranker 模型初始化成功")
    except Exception as e:
        logger.error(f"初始化远程 Reranker 模型失败: {e}", exc_info=True)
        return None
    return _reranker_model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    reranker = get_reranker_model()

    query = "1956年发生了哪一事件标志着人工智能这一学科的正式诞生？"
    documents = [
        "1950 年，艾伦·图灵发表了其具有里程碑意义的论文《计算机与智能》，将图灵测试作为衡量智能的标准，这一概念在人工智能的哲学研究和发展中具有基础性意义。",
        "1956 年的达特茅斯会议被认为是人工智能作为一个学科领域的诞生之地；在此会议上，约翰·麦卡锡等人创造了「人工智能」这一术语，并明确了其基本目标.",
        "1951 年，英国数学家兼计算机科学家艾伦·图灵也开发出了首个用于下棋的程序，这展示了人工智能在游戏策略方面的一个早期应用实例.",
        "1955 年，艾伦·纽厄尔、赫伯特·A·西蒙和克利夫·肖共同发明的「逻辑理论家」程序标志着首个真正的人工智能程序的诞生，该程序能够解决逻辑问题，类似于证明数学定理。."
    ]
    pairs = [(query, doc) for doc in documents]
    scores = reranker.compute_score(pairs)
    print(scores)
