"""ch09 数据飞轮流水线:问题标准化 + 查重(模型一次输出,README 形状)→ 待审队列。

批处理语义(用户拍板:定时批处理,不做近实时):
- 游标 = low_confidence_questions.matched_review_id IS NULL,处理完回写,天然幂等可重跑;
- 串行逐条:同批同义问题第二条能命中第一条刚建的行,不重复建缺口;
- 命中任何状态的候选都只累加 occurrence_count(驳回即终审,不复活);
- 解析失败/幻觉 id:该条跳过并告警,游标留在原地下轮重试。
"""
import logging

from pydantic import BaseModel, Field

from app.core import llm
from app.core.llm import get_chat_model
from app.core.prompts import FLYWHEEL_NORMALIZE_PROMPT
from app.db import repository

logger = logging.getLogger(__name__)


class NormalizeResult(BaseModel):
    normalized_question: str = Field(description="FAQ 式标准问题")
    matched_question_id: int | None = Field(default=None, description="命中候选 id,无同类为 null")
    ai_suggested_answer: str = Field(default="", description="示例答案备查")


def _chain():
    return FLYWHEEL_NORMALIZE_PROMPT | llm.structured(NormalizeResult)


async def normalize_and_match(raw_question: str, candidates: list[dict]) -> NormalizeResult:
    """一次模型调用输出 {normalized_question, matched_question_id, ai_suggested_answer}。"""
    cand_text = "\n".join(
        f"- id={c['id']}: {c['normalized_question']}" for c in candidates) or "(无候选)"
    return await _chain().ainvoke({"raw_question": raw_question, "candidates": cand_text})


async def process_pending(limit: int = 50) -> dict:
    """扫未归并的池内问题,逐条标准化+查重,写待审队列并回写归并落点。返回本轮统计。

    游标机制:只处理 low_confidence_questions 表里 matched_review_id IS NULL 的行,
    处理完回写 matched_review_id —— 重跑自动跳过已处理的,天然幂等。

    Args:
        limit: 本轮最多处理多少条池内问题。

    Returns:
        本轮统计 {processed, merged, created, skipped}。
        例:{'processed': 2, 'merged': 1, 'created': 1, 'skipped': 0}
        processed = merged + created(skipped 的不计入 processed)。
    """
    # 游标查询:只捞"还没归并落点"的问题(matched_review_id IS NULL),带上限
    # 例:rows = [LowConfidenceQuestion(id=5, raw_question='多少钱包邮'...), …]
    rows = await repository.fetch_unmatched_low_conf(limit)
    # 本轮统计计数器:processed=merged+created(skipped 的不进 processed)
    stats = {"processed": 0, "merged": 0, "created": 0, "skipped": 0}
    # 串行逐条处理(不并发):同批同义问题第二条能命中第一条刚建的行,不重复建缺口
    for row in rows:
        # 每条都现拉查重候选:同批新建的行也能进后面问题的候选(串行的意义);
        # 多拉 1 条用于判断是否真被截断(恰好 200 条时不误报"截断")
        fetched = await repository.list_review_candidates(limit=201)
        truncated = len(fetched) > 200
        candidates = fetched[:200]
        try:
            # 一次模型调用同时干两件事:把口语问题标准化 + 和候选查重(命中就给 id)
            # 例:r = NormalizeResult(normalized_question='包邮门槛是多少',
            #                        matched_question_id=None, ai_suggested_answer='满 99 元包邮')
            r = await normalize_and_match(row.raw_question, candidates)
        except Exception:
            # 标准化失败(上游超时等):跳过并告警,游标(matched_review_id)留在原地,下轮重试
            logger.warning("flywheel 标准化失败 lcq=%s(跳过,下轮重试)", row.id, exc_info=True)
            stats["skipped"] += 1
            continue
        mid = r.matched_question_id
        if mid is not None:
            # 幻觉防御:模型给的命中 id 必须真的在候选里;不在就是幻觉 id,跳过下轮重试
            if not any(c["id"] == mid for c in candidates):
                logger.warning("flywheel 幻觉 id=%s lcq=%s(候选里不存在,跳过下轮重试)", mid, row.id)
                stats["skipped"] += 1
                continue
            # 真命中已有缺口:只给那条缺口 occurrence_count + 1(被问的人越多越靠前),不新建
            # 例:候选里已有"包邮门槛是多少"(id=3),本条归并到它 → review_id=3
            await repository.increment_occurrence(mid)
            review_id = mid
            stats["merged"] += 1
        else:
            # 无同类:按标准问法新建一条知识缺口进待审队列(答案留给人工补)
            review_id = await repository.insert_review_item(
                r.normalized_question, r.ai_suggested_answer or None)
            stats["created"] += 1
        # 回写游标:本条池内问题标记"已归并到 review_id"——下次 process_pending 不再捞它
        await repository.set_matched_review(row.id, review_id)
        stats["processed"] += 1
        # 逐条留痕:归并还是新建、候选是否被截断(截断意味着查重覆盖不全,读者自知)
        logger.info("flywheel lcq=%s → review=%s(%s)%s", row.id, review_id,
                    "归并" if mid is not None else "新建",
                    " [候选已截断200,查重覆盖不全]" if truncated else "")
    return stats
