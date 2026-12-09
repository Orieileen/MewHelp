from typing import Literal

from pydantic import BaseModel, Field

from app.config import settings
from app.core import llm
from app.core.llm import get_chat_model
from app.core.prompts import INTENT_CLASSIFY_PROMPT

INTENTS = ("物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "人工", "闲聊", "其他")


class _Intent(BaseModel):
    intent: Literal["物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "人工", "闲聊", "其他"] = Field(
        description="九类意图之一")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="判断把握 0-1")


async def classify(query: str, history: str = "") -> dict:
    """九类意图 + confidence(ch08 增「人工」:明确要求建工单/转人工)。扁平字段避开 glm 嵌套 502;
    解析失败/越界 → 归「其他」(最保守兜底,替换 ch05 的回退闲聊)。
    模型默认走 settings.intent_model(空则回落 chat_model)——先求准。

    Args:
        query: 待判的完整问句(nodes.classify_intent 传 resolved_query 补全后的问法)。
            例:"猫砂盆怎么清洗"
        history: 最近几轮对话文本(意图可能漂移,单句判不准时靠历史兜);空串会被替换成 "(无)"。

    Returns:
        {intent, confidence}。intent 取 INTENTS 九个中文值之一。
        例:{"intent": "商品咨询", "confidence": 0.95};
        模型调用失败或意图越界时 {"intent": "其他", "confidence": 0.0}。
    """
    # 拿"结构化输出的意图模型":输出被 _Intent schema 拽着(九选一的 Literal + 0~1 置信度),
    # slot="intent" 让它走 .env 里 INTENT_* 那组配置(空则回落 CHAT 组)——意图识别可单独换更准的模型
    model = llm.structured(_Intent, slot="intent")
    try:
        # 拼链判意图:提示词(INTENT_CLASSIFY_PROMPT)| 结构化模型;历史为空喂 "(无)" 占位
        # 例:返回 _Intent 对象,intent='商品咨询', confidence=0.95
        r: _Intent = await (INTENT_CLASSIFY_PROMPT | model).ainvoke(
            {"query": query, "history": history or "(无)"})
    except Exception:
        # 判定失败(超时/解析不出)按最保守处理:归「其他」、置信 0
        # 「其他」走 fallback_script 出口 —— 拿不准的宁可兜底话术,不冒险分流
        return {"intent": "其他", "confidence": 0.0}
    # 双保险:模型万一吐了九类之外的值(如自造的"物流查询"),归「其他」再走一次保守兜底
    intent = r.intent if r.intent in INTENTS else "其他"
    # 正常返回:意图 + 置信度(float 收紧类型)
    return {"intent": intent, "confidence": float(r.confidence)}
