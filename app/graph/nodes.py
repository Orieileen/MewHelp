import json
import logging
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from app.config import settings
from app.core import coref
from app.core import intent as intent_mod
from app.core import memory
from app.core import query_understanding, retrieval, selfcheck
from app.core.confidence import compute_evidence_confidence, snapshot_from_hits
from app.core.llm import get_chat_model
from app.core.observability import tag_intent
from app.core.prompts import (
    AGENT_SYSTEM, COMPLAINT_REPLY_TEXT, FALLBACK_REPLY_TEXT,
    REFUND_JUDGE_HINT, SCRIPT_REPLY_CHITCHAT, SCRIPT_REPLY_OTHER,
)
from app.db import repository
from app.graph.routing import INTENT_TO_ROUTE
from app.tools import business, engine, registry

logger = logging.getLogger(__name__)

COMPLAINT_REPLY = COMPLAINT_REPLY_TEXT
FALLBACK_REPLY = FALLBACK_REPLY_TEXT


def _user_text(state) -> str:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            return m.content or ""
    return ""


def _history_text(state, max_turns: int = 6) -> str:
    """摘要行 + 滑窗内最近若干轮(不含本轮最后一条 human),供 coref/意图读上下文。
    ch07:先按摘要边界切窗再取尾——跨滑窗的指代(「最开始那个订单」)靠摘要行兜住。"""
    msgs = memory.build_window(state.get("messages", []),
                               state.get("summary_upto_msg_id") or 0,
                               state.get("layer1_from_msg_id") or 0)
    prior = msgs[:-1] if msgs else []
    lines = []
    for m in prior[-max_turns:]:
        role = "用户" if isinstance(m, HumanMessage) else "客服"
        text = m.content if isinstance(m.content, str) else ""
        if text:
            lines.append(f"{role}:{text}")
    body = "\n".join(lines)
    head = memory.summary_line(state.get("summary"))
    return f"{head}\n{body}".strip() if head else body


# 4+ 位连续数字视作订单号;用 lookaround 而非 \b——CJK 与数字同属 \w,\b 在「订单1001」处不成立
_ORDER_RE = re.compile(r"(?<!\d)(\d{4,})(?!\d)")


def _extract_order_id(text: str) -> str | None:
    m = _ORDER_RE.search(text or "")
    return m.group(1) if m else None


async def fetch_order(state) -> dict:
    """退款子流程第一步:抽订单号;缺了、或者报的不是自己的单,都 interrupt 弹订单选择器
    等前端点选(resume 回填);拿到后 order_snapshot 取订单数据。
    interrupt 之前只做只读(resume 时本节点从头重跑)。

    归属校验放在这里而不是只放在工具里:退款子流程是确定性节点,不经 agent_tools,
    工具那道校验够不着。用户随口报的号、resume 端点回传的号,都得过同一道判断。"""
    uid = state.get("user_id", "")
    oid = state.get("order_id") or _extract_order_id(
        state.get("resolved_query") or _user_text(state))
    while not business.owns_order(uid, str(oid or "")):
        orders = business.list_user_orders(uid)                        # 只读,可安全重跑
        oid = interrupt({"type": "select_order", "orders": orders})    # resume 回填订单号
    data = business.order_snapshot(oid)
    return {"order_id": oid, "order_data": data,
            "trace": {"fetch_order": {"order_id": oid}}}


async def retrieve_policy(state) -> dict:
    """退款子流程强制检索政策:Query 扩写 3 条 → 多 query 各检索一次 → 按 chunk id 去重合并
    (保留每 id 最高分)→ 按分降序拼编号证据。产出注入 main_agent 作「能不能退」的判据(README L194:
    不让模型凭记忆答)。库里知识一份,扩写只在检索侧现查现用。"""
    base = state.get("resolved_query") or _user_text(state)
    od = state.get("order_data") or {}
    seed = f"{base} {od.get('status', '')}".strip()
    queries = await query_understanding.expand_queries(seed)

    merged: dict = {}                       # chunk id -> 最高分 hit
    for q in queries:
        for h in await retrieval.search_knowledge(q, strategy="hybrid_rerank", bm25_text=q):
            cur = merged.get(h["id"])
            if cur is None or h["rerank_score"] > cur["rerank_score"]:
                merged[h["id"]] = h
    ranked = sorted(merged.values(), key=lambda h: h["rerank_score"], reverse=True)
    arranged = retrieval.arrange_head_tail(ranked)
    citations = [
        {"n": i + 1, "id": h["id"], "section_path": h["section_path"],
         "question": h["question"], "answer": h["answer"], "content_type": h["content_type"]}
        for i, h in enumerate(arranged)
    ]
    evidence = "\n".join(f"[{c['n']}] {c['question']}: {c['answer']}" for c in citations)
    return {"evidence": evidence, "citations": citations,
            "trace": {"retrieve_policy": {"queries": queries, "hits": len(ranked)}}}


async def script_reply(state) -> dict:
    """fallback_script 出口:闲聊/其他 兜底话术(零模型),按 intent 分文案——闲聊把话题引回产品,
    其他请用户说具体些。分流后立即命中、不进 Agent。
    (与 ch05 知识路证据弱的 fallback_reply 是两码事,名字相近但不同节点、不同触发点,勿混。)"""
    text = SCRIPT_REPLY_OTHER if state.get("intent") == "其他" else SCRIPT_REPLY_CHITCHAT
    return {"answer": text, "trace": {"route": "fallback_script"}}


async def complaint_reply(state) -> dict:
    """投诉:安抚话术 + 转人工/建工单两个可选项(后端不执行,交前端自选)。"""
    actions = [
        {"type": "transfer_human"},
        {"type": "create_ticket",
         "draft": {"description": _user_text(state), "ticket_type": "投诉"}},
    ]
    return {"answer": COMPLAINT_REPLY, "suggested_actions": actions,
            "trace": {"route": "complaint"}}


async def fallback_reply(state) -> dict:
    """置信度兜底:证据弱回兜底话术,并把问题落低置信池留给数据飞轮
    (ch09:source 打对标签 retrieval_low_conf/self_check,随条存召回快照给审核页)。
    话术让用户「联系人工客服」,转人工按钮就得一并递给前端(actions 帧),不能光嘴上说。"""
    source = state.get("fallback_source") or "retrieval_low_conf"
    signals = state.get("trace", {}).get("confidence_signals") or {}
    reason = (f"evidence_confidence={state.get('evidence_confidence', 0.0):.3f} "
              f"signals={json.dumps(signals, ensure_ascii=False)}")
    if source == "self_check":
        reason += f" self_check={state.get('trace', {}).get('self_check', '')}"
    # 快照语义三态:走了检索且有召回=列表;走了检索但零命中=[](审核页显示「已检索,零命中」,
    # 这是"真缺知识"的强信号);没走检索(非知识路兜底,fallback_source 为空)=NULL。
    walked_retrieval = bool(state.get("fallback_source"))
    snapshot = state.get("retrieved_snapshot") or ([] if walked_retrieval else None)
    await repository.insert_low_confidence(
        state.get("conversation_id"), _user_text(state), source, reason,
        retrieved_chunks=snapshot,
    )
    return {"answer": FALLBACK_REPLY,
            "suggested_actions": [{"type": "transfer_human"}],
            "trace": {"route": "fallback"}}


async def resolve_reference(state) -> dict:
    """指代消解 + Query 改写(合一):吃最近几轮历史把半截话补成完整问句;已完整则透传。
    写 resolved_query,供 classify_intent 与 refund_flow 检索共用(意图识别不再改写)。"""
    query = _user_text(state)
    history = _history_text(state)
    # ch07 验收可观测:每轮必经此节点,摘要行+滑窗在这一条日志里直接可见
    # (model_ctx 只在进 main_agent 的路由才有,闲聊/兜底路由靠这条看)
    logger.info("history_ctx conv=%s(摘要行+滑窗,coref/意图共用)\n%s",
                state.get("conversation_id"), history or "(无历史)")
    resolved = await coref.resolve(query, history)
    mode = "rewrite" if resolved != query else "passthrough"
    return {"resolved_query": resolved, "trace": {"coref": mode}}


async def classify_intent(state) -> dict:
    """意图四件套:八类 + confidence + 「其他」兜底。吃 resolved_query(空则回落原话)+ 最近历史
    判当前意图(应对物流→退款→物流漂移)。把归属出口 route 落进 State(供 _agent_messages 判注入、
    log 留痕;route_by_intent 条件边按同一 INTENT_TO_ROUTE 分流,单一来源不漂移)。

    Args:
        state: 图的共享便签板,取 resolved_query(上一站指代消解的产物)和 messages(拼最近历史)。

    Returns:
        写回 State 的四个字段。intent 取 INTENTS 九个中文值之一,route 是查 INTENT_TO_ROUTE
        译出的英文出口名。
        例:{'intent': '退款退货', 'intent_confidence': 0.92, 'route': 'refund_flow',
            'trace': {'intent': '退款退货', 'intent_confidence': 0.92, 'route': 'refund_flow'}}
    """
    # 取判意图用的问句:优先用上一站补全的完整问句;没补(空)则退回用户原话
    # 例:'它怎么退' 在上一站已补成 '猫砂盆怎么清洗',这里拿到的是后者
    query = state.get("resolved_query") or _user_text(state)
    # 让意图模块判:query + 最近历史一起给 LLM(单句判不准时靠历史兜,
    # 例:前几轮在聊物流,这轮说"我要退款"——结合历史才知道意图发生了漂移)
    r = await intent_mod.classify(query, _history_text(state))
    # 例:intent='退款退货', confidence=0.92
    intent, conf = r["intent"], r["confidence"]
    # 查分流表(routing.py 的 INTENT_TO_ROUTE 字典)定出口路线;不在表里的意图(如闲聊)回落 business
    # 和 build.py 的 route_by_intent 条件边查的是同一张表 —— 单一来源,条边和这里永远一致
    route = INTENT_TO_ROUTE.get(intent, "business")
    # ch09:意图进当前 trace 的 metadata+tag,Cost Control 按意图分堆
    tag_intent(intent, conf)   # ch09:意图进当前 trace 的 metadata+tag,Cost Control 按意图分堆
    # 写回 State:意图、置信度、出口路线,外加一份 trace 留痕
    # 条件边(route_by_intent)读到 route 后,图就往对应岔路走
    return {"intent": intent, "intent_confidence": conf, "route": route,
            "trace": {"intent": intent, "intent_confidence": conf, "route": route}}


async def retrieve_knowledge(state) -> dict:
    """知识类强制检索(复用 ch03/04 检索器):产出编号证据 + 证据强弱信号。
    ch09 把 ch05 最简机械闸升级成正式置信度闸(四信号加权,阈值评估集校准),
    闸位不动:检索后、进 Agent 前。快照规则:只要走了检索就存 Top3 快照——
    闸不过随落池写库;闸都过留在 state 供事后 👎 回捞(踩的往往是「检到了但答砸」)。

    Args:
        state: 图的共享便签板,取用户原话(messages 的最后一条 HumanMessage)。

    Returns:
        写回 State 的字段,三种结局共用前两样(evidence_confidence 分数 + retrieved_snapshot Top3 快照):
        - 闸 1 不过(数值置信度低) → evidence_strong=False + fallback_source='retrieval_low_conf';
        - 闸 2 不过(LLM 自评证据不够) → evidence_strong=False + fallback_source='self_check' + 失败原因;
        - 两闸都过 → evidence_strong=True + evidence(编号证据文本)+ citations(引用清单)。
        后续条件边 confidence_gate 读 evidence_strong 决定放行 main_agent 还是进 fallback_reply。
    """
    # 取用户原话(注意:是原话,不是 resolved_query —— 检索前的 Query 理解在下面自己做)
    query_raw = _user_text(state)
    # 第❶步 Query 理解:口语→标准问法 + 同义词扩展(❻ 精读过 understand 的全部逻辑)
    # 例:'多少钱包邮' → u: standard='这件商品多少钱包邮?', expanded=['运费','免邮','免运费',…]
    u = await query_understanding.understand(query_raw)
    # 标准问法留给向量路(干净,不污染语义);失败回落时 standard=原话
    query = u["standard"]
    # 标准问法 + 同义词拼接给 BM25 路(多一个词多一个命中入口;向量不吃这个,只吃上面的 query)
    bm25_text = query + (" " + " ".join(u["expanded"]) if u["expanded"] else "")

    # 第❷❸❹步:混合检索+精排(默认上线策略),query 喂向量路、bm25_text 喂关键词路
    # 例:hits = [{id:7, question:'退货政策', answer:'…', rerank_score:0.83}, …] 共 10 条
    hits = await retrieval.search_knowledge(
        query, strategy="hybrid_rerank", bm25_text=bm25_text)
    # 算证据置信度:四信号加权(top1 精排分/有效证据数/相对分差/关键条款命中,❻ 读过的 confidence.py)
    # 例:conf.score=0.52, conf.signals={'top1_score': 0.83, 'valid_count': 3, …}
    conf = compute_evidence_confidence(hits)
    # 三种结局都带的公共部分:置信分 + Top3 快照(审核页/👎回捞/落池都用,docstring 的快照规则)
    base = {"evidence_confidence": conf.score,
            "retrieved_snapshot": snapshot_from_hits(hits)}

    # 置信度闸(原机械闸升级):四信号加权总分低于校准阈值 → 证据弱,拒答落池
    # 闸 1(数值闸):分数 < 0.30(calibrate-confidence 校准的阈值) → 不进 Agent,直接判证据不足
    # fallback_source 标记是哪道闸拦的(retrieval_low_conf),落池时写入问题池的 source 列
    if conf.score < settings.evidence_confidence_threshold:
        return {**base, "evidence_strong": False, "fallback_source": "retrieval_low_conf",
                "trace": {"forced_rag": True, "evidence_confidence": conf.score,
                          "confidence_signals": conf.signals}}

    # 语义闸:生成前自评证据够不够(README 的 useful 判断;ch09 修正:这才是 self_check 入口)
    # 闸 2(语义闸):把证据拼成文本,让 LLM 自评"这些够不够回答这个问题"(selfcheck 的 useful 判断)
    # 数值闸管不了的(分数虚高但内容不搭边)由它兜住
    ev_texts = [f"{h['question']} {h['answer']}" for h in hits]
    chk = await selfcheck.check_sufficient(query, ev_texts)
    if not chk["useful"]:
        # 自评"不够" → 同样判证据不足落池,trace 里多留一句失败原因(self_check 的理由)
        return {**base, "evidence_strong": False, "fallback_source": "self_check",
                "trace": {"forced_rag": True, "evidence_confidence": conf.score,
                          "confidence_signals": conf.signals, "self_check": chk["reason"]}}

    # 两闸都过:准备证据包
    # 精排分最优的摆最前、次优摆最后(Lost in the Middle 对策,❻ 理论篇讲过的注意力盲区)
    arranged = retrieval.arrange_head_tail(hits)
    # 打包引用清单:每条带编号 n(1 起)+ 块 id + 标题路径等 —— 前端"来源"展示和答案引用 [n] 都用它
    citations = [
        {"n": i + 1, "id": h["id"], "section_path": h["section_path"],
         "question": h["question"], "answer": h["answer"], "content_type": h["content_type"]}
        for i, h in enumerate(arranged)
    ]
    # 拼编号证据文本,喂给 main_agent 的生成提示词([n] 对应 citations 里的 n,模型引用时标号)
    # 例:'[1] 退货政策: 自签收之日起 7 天内…\n[2] 运费险: 未购买运费险时…'
    evidence = "\n".join(f"[{c['n']}] {c['question']}: {c['answer']}" for c in citations)
    # 放行:证据强 + 证据文本 + 引用清单,交条件边 confidence_gate 放行 main_agent
    return {**base, "evidence_strong": True, "evidence": evidence, "citations": citations,
            "trace": {"forced_rag": True, "evidence_confidence": conf.score,
                      "confidence_signals": conf.signals}}


async def confidence_check(state) -> dict:
    """置信度兜底(生成前证据闸)的实体节点:留痕门控决策供可观测;
    强/弱的实际分流在其后的条件边 confidence_gate(读 evidence_strong)。"""
    decision = "strong" if state.get("evidence_strong") else "weak"
    return {"trace": {"confidence": decision}}


_KNOWLEDGE_EVIDENCE_HINT = (
    "\n\n## 已检索到的知识证据(请据此作答,每个关键结论后标注来源编号如[1];"
    "证据已给,不要再调用 query_faq;仍可按需调用订单/物流等工具)\n"
    "型号编号逐字复制证据里的写法,证据里没有的型号不要写;带条件的结论要连条件一起说。\n"
)


def _turn_context(state) -> str:
    """本轮才有的材料:检索证据 + 退款路的订单数据。没有就返回空串。

    顺序不能反:REFUND_JUDGE_HINT 的措辞是「下面给出该订单数据与检索到的退换货政策证据」,
    它假设证据已在前文给过。"""
    parts = []
    ss = memory.summary_system(state.get("summary"))
    if ss is not None:
        parts.append("\n\n" + ss.content)     # 摘要排最前:它讲的是更早发生的事
    if state.get("evidence"):
        parts.append(_KNOWLEDGE_EVIDENCE_HINT + state["evidence"])
    if state.get("route") == "refund_flow":
        parts.append(REFUND_JUDGE_HINT + json.dumps(state.get("order_data", {}), ensure_ascii=False))
    return "".join(parts)     # 三段文本逐字沿用原来的常量,一个字都不改:这次只挪位置,
                              # 措辞一起动的话出了问题分不清是缓存改动还是提示词改动


TURN_CTX_ID = "turn-ctx"   # 哨兵:日志里据此把注入块跟真实用户消息分开。只能用 id 不能用 name
                           # ——name 会被序列化发给上游,改变请求字节;id 不会。


def _with_turn_context(window: list, turn_ctx: str) -> list:
    """把本轮材料插在滑窗里最后一条用户消息之后。

    插在这个位置而不是整个列表末尾,是为了 ReAct 轮内也能命中前缀缓存:第 2 步的
    [Sys, 用户问, 材料, AI, Tool] 完整包含第 1 步的 [Sys, 用户问, 材料] 作前缀;
    追加到末尾则第 2 步变成 [Sys, 用户问, AI, Tool, 材料],公共前缀只到用户问那条。
    窗口里没有用户消息(极端裁剪回退分支)时退化成追加到末尾,不抛异常。"""
    msg = HumanMessage(turn_ctx, id=TURN_CTX_ID)
    for i in range(len(window) - 1, -1, -1):
        if isinstance(window[i], HumanMessage):
            return [*window[:i + 1], msg, *window[i + 1:]]
    return [*window, msg]


def _agent_messages(state) -> list:
    """拼装顺序固定(ch07):人设+红线 system → 滑窗原文 → 摘要与本轮材料(紧跟用户那句)。

    整条消息列表里**只有一条 SystemMessage**,内容恒为 AGENT_SYSTEM。这不是洁癖:
    上游的 chat template 会把列表里所有 system 消息上提、合并成一个头部块渲染,所以
    「摘要单独放第二条 system」等于把它拼在了 AGENT_SYSTEM 后面,工具 schema 被挤到
    可变内容之后 —— 而 prompt caching 按渲染后的前缀精确匹配,于是整段前缀全 miss。
    实测:无摘要的会话 cache_read=2048,摘要一进 system 就掉到 0。
    摘要因此跟证据一起走用户侧那条消息。

    滑窗=两个锚点切三段(层 1 原文 / 层 2 半压 / 层 3 已进摘要不出现) + trim_messages
    token 兜底;State 全量历史不动,这里只现拼精简版。

    Returns:
        发给模型的消息列表:第 1 项恒为 SystemMessage(人设+红线),其后是滑窗历史,
        本轮材料(摘要+检索证据+订单数据,若有)作为一条 HumanMessage 紧跟最后那条用户消息。
        例(知识路第 3 步):
        [SystemMessage(content='你是「喵喵优选」电商平台的智能客服「小喵」…铁律…'),   ← 恒定前缀(缓存友好)
         HumanMessage('你们发货一般多久啊', id='db-10'),                              ← 层2/层1 历史
         AIMessage('现货商品付款后 48 小时内发货…', id='db-11'),
         HumanMessage('## 早前对话摘要(更早轮次已压缩,其中事实可信)\\n用户咨询过退货运费…\\n\\n## 本轮检索证据\\n[1] 退货政策: 自签收之日起 7 天内…\\n[2] 运费险: …',
                      id='turn-ctx'),                                                 ← 摘要+证据紧跟用户那句
         HumanMessage('BE200 支持快充吗', id='db-15')]                                ← 本轮用户原话(最后一项)
    """
    window = memory.build_window(state.get("messages", []),
                                 state.get("summary_upto_msg_id") or 0,
                                 state.get("layer1_from_msg_id") or 0)
    turn_ctx = _turn_context(state)
    if turn_ctx:
        window = _with_turn_context(window, turn_ctx)
    return [SystemMessage(AGENT_SYSTEM), *window]


def _log_model_context(state, msgs) -> None:
    """ch07 验收可观测:把实际发给模型的摘要与滑窗打进日志(log/app.log)。
    摘要本就几十到两百字,打全文;滑窗每条打角色+前 40 字。"""
    # 本轮材料块虽然也是 HumanMessage,但它不是用户说的话,从滑窗里摘出来单独报,
    # 否则「window=N条」会凭空多一条,验收时读不准
    ctx_block = next((m for m in msgs if getattr(m, "id", None) == TURN_CTX_ID), None)
    window = [m for m in msgs
              if not isinstance(m, SystemMessage) and getattr(m, "id", None) != TURN_CTX_ID]
    lines = []
    for m in window:
        text = m.content if isinstance(m.content, str) else ""
        lines.append(f"  [{m.type}] {text[:40]!r}")
    logger.info(
        "model_ctx conv=%s step=%s summary=%r window=%s条 本轮材料=%s tokens≈%s\n%s",
        state.get("conversation_id"), state.get("steps", 0),
        state.get("summary") or "(无)", len(window),
        f"{len(ctx_block.content)}字" if ctx_block else "无",
        memory.count_tokens(msgs), "\n".join(lines),
    )


async def main_agent(state, config=None) -> dict:
    """ReAct 推理步:调模型(带工具),累加 steps 与 token 消耗。
    注:streaming=True 下 ChatOpenAI 默认不回传 usage_metadata;usage 回传已在
    get_chat_model 统一收口(ch09 stream_usage=True),这里不再单独 bind。

    Args:
        state: 图的共享便签板,取 messages(拼记忆上下文)/steps+tokens_used(累加计数)。
        config: LangGraph 运行配置(含 langfuse 回调的 trace 关联),原样透传给模型调用。

    Returns:
        写回 State 的三样:本步的 AI 消息(messages 追加,add_messages reducer 收)、
        步数+1、token 消耗累加。
        例:{'messages': [AIMessage(tool_calls=[调 query_order], …)], 'steps': 2, 'tokens_used': 1840}
    """
    # 取当前可用的全部工具清单:内置 @tool + 两台 MCP 外部服务,合并成一叠"工具名片"
    # ch08 现问现拿:每轮现拉而不是启动时缓存 —— 工具清单动态变化(如 MCP 服务重启增减)
    specs = await registry.get_all_specs()   # ch08 现问现拿:内置+MCP 合并清单,每轮现拉
    # 拿聊天模型并把工具清单绑上去:bind_tools 后模型知道有哪些工具可调、各自要什么参数
    # (输出的是 OpenAI 风格的 tool_calls 调用意图,不是执行结果;执行在下一站 agent_tools)
    model = get_chat_model(streaming=True).bind_tools([s.tool for s in specs])
    # 拼装本轮要发给模型的完整消息列表(唯一一条 system 人设+红线 + 滑窗历史 + 摘要与本轮材料)
    msgs = _agent_messages(state)
    # 把实际发出去的上下文打进日志(ch07 验收:摘要/滑窗/本轮材料/tokens 一目了然)
    _log_model_context(state, msgs)   # ch07:摘要+滑窗进日志,验收 tail -f 可见
    # 调模型:这是本节点的核心动作 —— 模型读完上下文,输出"回答"或"要调工具"的决策
    # 例:ai = AIMessage(content='', tool_calls=[{name:'query_order', args:{order_id:'MH…'}}])
    #     (要调工具时 content 为空,决策在 tool_calls 里;不需要工具时 content=完整回答)
    ai: AIMessage = await model.ainvoke(msgs, config)
    # 取本次调用的 token 用量(usage_metadata 靠 get_chat_model 的 stream_usage=True 回传)
    usage = ai.usage_metadata or {}
    used = usage.get("total_tokens", 0)
    # 前缀缓存命中数:system + tools 那段稳定前缀有没有真被复用,只能靠上游报的这个数看。
    # 上游不报就是 0,不代表没命中(得去服务商控制台看),别据此下结论。
    cached = (usage.get("input_token_details") or {}).get("cache_read", 0)
    # 打一步日志:第几步/输入多少/缓存命中多少/总消耗 —— ReAct 每转一圈留一笔账
    logger.info("agent_step conv=%s step=%s input=%s cache_read=%s total=%s",
                state.get("conversation_id"), state.get("steps", 0) + 1,
                usage.get("input_tokens", 0), cached, used)
    # 写回 State:AI 消息追加进 messages(add_messages reducer 收),
    # steps+1(should_continue 据此判断是否超过 max_agent_steps),token 累加(成本账)
    return {"messages": [ai],
            "steps": state.get("steps", 0) + 1,
            "tokens_used": state.get("tokens_used", 0) + used}


async def agent_tools(state) -> dict:
    """ReAct 行动步(ch08):一切工具经统一执行引擎。create_ticket(唯一写操作)走确认流——
    参数齐则节点顶部 interrupt 推工单预览(interrupt 前只做纯计算,resume 重跑安全,照 fetch_order
    范式);参数缺则交引擎按「校验拦下」回灌,模型自然向用户追问,不弹卡。
    submit_refund 仍拦成前端退款表单(ch06 语义不变)。

    Args:
        state: 图的共享便签板。取 messages(最后一个 AI 消息里的 tool_calls 是要执行的工具调用)、
              conversation_id/user_id(工具执行的身份与审计)、suggested_actions(往后续按钮)。

    Returns:
        写回 State 的两样:tool_msgs(每条 tool_call 一条 ToolMessage 执行结果,回灌给模型看)
        和可选的 suggested_actions(退款表单/选单列表等前端按钮)。
        例:{'messages': [ToolMessage(content='订单已发货…', tool_call_id='call_x', name='query_order')],
            'suggested_actions': [{'type': 'refund_form', 'draft': {…}}]}
    """
    # 取最后一个 AI 消息:main_agent 的决策(tool_calls 列表)就在它身上
    last = state["messages"][-1]
    # 会话 id 和用户 id:工具执行要拿它们查库/审计(如校验订单归属)
    cid = state.get("conversation_id", 0)
    uid = state.get("user_id", "")
    # 现拉工具清单并按名字索引(和 main_agent 同款"现问现拿"),执行引擎按名取工具本体
    specs = {s.name: s for s in await registry.get_all_specs()}   # ch08:执行侧同样现拉

    # 建工单确认:先纯校验(无副作用),参数齐才 interrupt;resume 回 {"confirmed": bool}
    # 挑出本轮 tool_calls 里的 create_ticket(唯一写操作,必须让用户确认后才真建)
    ticket_calls = [tc for tc in last.tool_calls if tc["name"] == "create_ticket"]
    tspec = specs.get("create_ticket")
    decision = None
    # 纯校验参数是否齐全(validate 无副作用;resume 重跑本节点时也安全):
    # 参数齐 → interrupt 暂停整张图,把工单预览推给前端等用户点"确认/取消";
    # 用户点完 → stream_resume 用 Command(resume=decision) 续跑,decision 接住点选结果
    if ticket_calls and tspec is not None \
            and engine.validate_args(tspec, dict(ticket_calls[0].get("args") or {})) is None:
        first_args = ticket_calls[0]["args"]
        # 例:decision = {"confirmed": True}  (用户在预览卡片上点了确认)
        decision = interrupt({"type": "confirm_ticket",
                              "preview": {"ticket_type": first_args.get("ticket_type", "咨询"),
                                          "description": first_args.get("description", "")}})

    # 收集本轮所有工具的执行结果(每条 tool_call 配一条 ToolMessage)
    tool_msgs = []
    # 快捷按钮续接:保留 State 里已有的,本轮再往里加(退款表单/选单列表)
    actions = list(state.get("suggested_actions", []))
    not_owned = False        # 这一轮有没有人报了不属于自己的订单号
    # 逐条执行工具调用(模型可能一口气调多个)
    for tc in last.tool_calls:
        if tc["name"] == "submit_refund":
            # submit_refund 在这里就被拦成前端表单、不进执行引擎,所以工具内那道归属校验
            # 对它不生效,得在拦截之前判一次。不然退款入口就成了绕过校验的后门。
            # 归属校验:这个订单号真的是当前用户的吗?(防用户拿别人的单退款)
            if not business.owns_order(uid, str(tc["args"].get("order_id") or "")):
                not_owned = True
                # 不是他的单 → 回一条 error ToolMessage,并明确指示模型怎么向用户解释
                tool_msgs.append(ToolMessage(
                    content="没有找到这位用户的这笔订单,本次不发起退款。请如实告知没查到,"
                            "并让用户从下面列出的订单里选一笔,不要再调用任何工具。",
                    tool_call_id=tc["id"], name="submit_refund", status="error"))
                continue
            # 是他的单 → 不真执行,拦成前端退款表单(用户在表单上最终确认)
            actions.append({"type": "refund_form",
                            "draft": {"order_id": tc["args"].get("order_id", ""),
                                      "reason": tc["args"].get("reason")}})
            # 回灌 ToolMessage 并指示模型:一句话说明可以退款,然后停
            tool_msgs.append(ToolMessage(
                content="已把『提交退款工单』选项交给用户确认。请用一句话说明这一单可以退款并停止,不要再调用任何工具。",
                tool_call_id=tc["id"], name="submit_refund"))
        elif tc["name"] == "create_ticket" and decision is not None:
            if tc is ticket_calls[0]:
                # resume 值形状守卫:同一 resume 端点服务两种中断,错配(如传了 order_id 字符串)
                # 一律按未确认处理——宁可让用户重来,不让节点炸
                if isinstance(decision, dict) and decision.get("confirmed"):
                    # 用户点了确认 → 真正执行建单(confirmed=True 传给引擎跳过再问)
                    run = await engine.execute_tool_call(tc, cid, specs, confirmed=True,
                                                        user_id=uid)
                else:
                    # 用户点了取消(或 resume 值形状不对) → 不建单,把"别再发起"的否决理由回灌
                    run = await engine.execute_tool_call(
                        tc, cid, specs, confirmed=False, user_id=uid,
                        deny_note="用户在工单预览卡片上点了取消,本次不建单。请勿再发起,除非用户再次明确要求。")
                # 执行结果(成功工单号 / 取消说明)打包成 ToolMessage
                tool_msgs.append(run.tool_message)
            else:
                # 模型一口气发了多个 create_ticket → 只处理第一个,其余回 error(一次只建一张)
                tool_msgs.append(ToolMessage(content="一次只处理一个建工单请求,本次调用已忽略。",
                                             tool_call_id=tc["id"], name="create_ticket",
                                             status="error"))
        else:
            # 其余全部工具(含参数缺失的 create_ticket):统一执行引擎跑
            # (参数缺失时引擎校验拦下并回灌错误说明,模型自然向用户追问,不弹卡)
            run = await engine.execute_tool_call(tc, cid, specs, user_id=uid)
            # query_order 特殊:顺带校验查的订单是否属于当前用户(防越权查别人的单)
            if tc["name"] == "query_order" and not business.owns_order(
                    uid, str((tc.get("args") or {}).get("order_id") or "")):
                not_owned = True
            # 执行结果打包成 ToolMessage
            tool_msgs.append(run.tool_message)
    # 拒绝之后给一条出路:把他名下的单亮出来点选,否则他既查不到,也不知道自己的单号是多少
    if not_owned:
        actions.append({"type": "select_order", "orders": business.list_user_orders(uid)})
    # 写回 State:本轮全部工具结果回灌进 messages(下一轮 main_agent 读着它们继续思考),
    # 有新按钮则一并带出去
    out = {"messages": tool_msgs}
    if actions:
        out["suggested_actions"] = actions
    return out


def resolve_answer(state) -> str:
    """最终答复:确定性节点写在 state['answer'];Agent 答复取最后一条 AIMessage 文本。"""
    if state.get("answer"):
        return state["answer"]
    for m in reversed(state.get("messages", [])):
        if isinstance(m, AIMessage):
            content = m.content
            if isinstance(content, str):
                return content
            return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


async def log_node(state) -> dict:
    """日志记录:留痕 intent/route/trace(可观测地基),并落 MySQL 一条 assistant 消息(审计)。"""
    logger.info(
        "turn conv=%s intent=%s route=%s resolved=%r trace=%s",
        state.get("conversation_id"), state.get("intent"), state.get("route"),
        state.get("resolved_query"), state.get("trace", {}),
    )
    answer = resolve_answer(state)
    if state.get("conversation_id"):
        await repository.append_message(state["conversation_id"], "assistant",
                                        content=answer or None)
    return {}
