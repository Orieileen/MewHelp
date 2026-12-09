import logging
from collections.abc import AsyncIterator

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from app.config import settings
from app.core import summarizer
from app.core.observability import attach_observability
from app.config import settings
from app.core import budget, memory
from app.db import repository
from app.graph.build import build_graph

logger = logging.getLogger(__name__)

# 会流式吐答复 token 的节点(其余节点的模型调用 token 不进 delta)
ANSWER_NODES = {"main_agent"}
# 确定性节点把答复写在 state['answer'],整块作为 delta 吐出
DETERMINISTIC_ANSWER_NODES = {"script_reply", "complaint_reply", "fallback_reply"}
# 产出编号引用的检索节点(知识路 retrieve_knowledge + 退款政策路 retrieve_policy)
CITATION_NODES = {"retrieve_knowledge", "retrieve_policy"}

_graph = None
_cm = None  # AsyncSqliteSaver context manager,持有以免被 GC


class ConversationNotFound(Exception):
    pass


async def init_graph() -> None:
    """lifespan 起:开持久 checkpointer + setup + 编译图。

    在 FastAPI 的 lifespan(main.py)里调用:服务接受第一个请求之前建好图,
    运行期所有请求共享同一张图(_graph 单例);close_graph 时对应关闭。
    """
    # 声明写入模块级全局变量(不写 global 的话赋值会创建局部变量,外部 get_graph() 拿不到)
    global _graph, _cm
    # 创建 SQLite 持久化存储的上下文管理器(此刻还没真正打开连接)——checkpointer 的 State 抽屉就存这个库
    # 库文件路径来自 .env 的 CHECKPOINTER_DB_PATH(默认 data/ch05_checkpoints.sqlite)
    _cm = AsyncSqliteSaver.from_conn_string(settings.checkpointer_db_path)
    # 真正打开连接:进入异步上下文管理器。必须持有 _cm 本身,防止连接被垃圾回收
    checkpointer = await _cm.__aenter__()
    # 在库里建 LangGraph 需要的表(首次启动时执行;表已存在则跳过)
    await checkpointer.setup()
    # 组装并编译整张图:16 个节点接线(build_graph)+ 挂 checkpointer(会话状态抽屉)
    # + 挂 Langfuse 回调(编译时挂一次全图自动 trace;未配置 Langfuse 时原样返回,零依赖)
    # 产物存进全局 _graph —— 运行期 get_graph() 返回的都是它
    _graph = attach_observability(build_graph(checkpointer=checkpointer))
    # 启动日志:记录 checkpointer 库文件路径,确认图已就绪
    logger.info("图已编译,checkpointer=%s", settings.checkpointer_db_path)


async def close_graph() -> None:
    global _graph, _cm
    if _cm is not None:
        await _cm.__aexit__(None, None, None)
        _cm = None
    _graph = None


def get_graph():
    if _graph is None:
        raise RuntimeError("图未初始化,应在 FastAPI lifespan 调 init_graph()")
    return _graph


async def get_turn_snapshot(conversation_id: int) -> dict:
    """👎 快照尽力回捞(ch09):读该会话 checkpointer 终态,返回最近一轮的用户问题与召回快照。
    调用方拿去比对被踩的 question,对得上才用快照——踩历史消息时快照可能已是别轮的,不硬塞。"""
    config = {"configurable": {"thread_id": str(conversation_id)}}
    st = await get_graph().aget_state(config)
    values = getattr(st, "values", None) or {}
    question = ""
    for m in reversed(values.get("messages", [])):
        if getattr(m, "type", "") == "human":
            question = m.content if isinstance(m.content, str) else ""
            break
    return {"question": question, "snapshot": values.get("retrieved_snapshot") or []}


def dedup_actions(actions: list) -> list:
    """跨多个 ReAct 轮次累积的 suggested_actions 可能重复(如 agent 多次提议
    create_ticket);按 type 去重,保留每种 type 首次出现的那条。"""
    seen = set()
    out = []
    for action in actions:
        t = action.get("type")
        if t in seen:
            continue
        seen.add(t)
        out.append(action)
    return out


async def _ensure_conversation(user_id: str,
                               conversation_id: int | None) -> tuple[int, str, int, int]:
    """返回 (cid, summary, summary_upto_msg_id, layer1_from_msg_id):
    入口一次库读把摘要和两个分层锚点一并带出。"""
    if conversation_id is None:
        return await repository.create_conversation(user_id), "", 0, 0
    conv = await repository.get_conversation(conversation_id)
    if conv is None:
        raise ConversationNotFound(conversation_id)
    return (conversation_id, conv.summary or "",
            conv.summary_upto_msg_id or 0, conv.layer1_from_msg_id or 0)


def _graph_input(user_id: str, message: str, cid: int, msg_id: int,
                 summary: str, summary_upto: int, layer1_from: int = 0) -> dict:
    # 显式重置每轮的输出通道:checkpointer 按 thread_id 持久化 State,这些无 reducer 的标量
    # 会跨轮残留(如上一轮闲聊/投诉的 answer、建工单可选项串到本轮),须在入口清零。
    # messages 有 add_messages reducer(追加=跨轮历史),不清;steps/tokens_used 是本轮预算。
    # ch07:用户消息带 db-{msg_id} 锚点(滑窗与摘要边界对齐);summary 两字段每轮从库刷新。
    return {"messages": [HumanMessage(message, id=f"db-{msg_id}")], "user_id": user_id,
            "conversation_id": cid, "steps": 0, "tokens_used": 0,
            "answer": "", "suggested_actions": [], "evidence": "",
            "evidence_strong": False, "citations": [],
            "evidence_confidence": 0.0, "fallback_source": "", "retrieved_snapshot": [],
            "resolved_query": "", "intent_confidence": 0.0,
            "order_id": "", "order_data": {},
            "summary": summary, "summary_upto_msg_id": summary_upto,
            "layer1_from_msg_id": layer1_from,
            "trace": None}  # merge 通道:None=重置哨兵(见 merge_dict),清上一轮 trace 残留


def _interrupt_payload(state: dict):
    """从终态提取中断负载(整个 __interrupt__[0].value:含 type + orders/preview 等);
    无中断返回 None。ch08 起中断不止订单选择器,负载透传、消费方按 type 分发。"""
    intr = state.get("__interrupt__")
    if not intr:
        return None
    return intr[0].value


async def _final_state(cid: int) -> dict:
    """流式跑完后从 checkpointer 取终态。astream 不返回终态,分层判断要靠它。"""
    snap = await get_graph().aget_state({"configurable": {"thread_id": str(cid)}})
    return snap.values if snap else {}


async def settle_layers(cid: int, state: dict | None,
                        summary_upto: int, layer1_from: int) -> None:
    """轮末结算分层:层 1 超预算就把起点往后挪一批。

    纯计算,不调模型,不阻塞。挪一次挪到位、两次之间不动——边界稳住,渲染才逐字节
    稳定,前缀缓存才保得住;每轮微调等于每轮重写中间内容,缓存天天作废。

    state 传 None 时自己去 checkpointer 取(流式路径拿不到终态)。整段吞异常:
    这是轮末的锦上添花,不能影响已经发出去的回复。"""
    try:
        if state is None:
            state = await _final_state(cid)
        msgs = (state or {}).get("messages") or []
        if not msgs:
            return
        l1_budget = int(budget.compute().sliding * settings.layer1_ratio)
        _, layer1_tok = memory.layer_tokens(msgs, summary_upto, layer1_from)
        if layer1_tok <= l1_budget:
            return
        new_from = memory.next_layer1_from(msgs, summary_upto, l1_budget)
        if new_from > layer1_from:
            await repository.update_layer1_from(cid, new_from)
            logger.info("层1 降级 conv=%s %s→%s(层1 %s > 预算 %s)",
                        cid, layer1_from, new_from, layer1_tok, l1_budget)
    except Exception:
        logger.exception("分层结算失败 conv=%s(不影响本轮回复)", cid)


async def run_turn(user_id, message, conversation_id) -> dict:
    """非流式:落 user 消息 → ainvoke → 返回终态(供 /api/agent、eval)。遇 interrupt 带 orders。"""
    cid, summary, upto, layer1 = await _ensure_conversation(user_id, conversation_id)
    msg_id = await repository.append_message(cid, "user", content=message)
    # ch09:langfuse_session_id 让同一会话多轮在 Langfuse 界面串成一组(未挂回调时无害)
    config = {"configurable": {"thread_id": str(cid)},
              "metadata": {"langfuse_session_id": str(cid)}}
    final = await get_graph().ainvoke(
        _graph_input(user_id, message, cid, msg_id, summary, upto, layer1), config)
    await settle_layers(cid, final, upto, layer1)  # 层1 超预算就降级一批(纯计算)
    await summarizer.maybe_schedule_summary(cid)   # ch07 轮后触发检查(后台跑,不阻塞返回)
    return {"conversation_id": cid, "state": final, "interrupt": _interrupt_payload(final)}


async def resume_turn(conversation_id: int, resume_value) -> dict:
    """非流式续跑(供 /api/agent、eval):Command(resume) 回填后跑到下一个中断或结束。"""
    if await repository.get_conversation(conversation_id) is None:
        raise ConversationNotFound(conversation_id)
    config = {"configurable": {"thread_id": str(conversation_id)},
              "metadata": {"langfuse_session_id": str(conversation_id)}}
    final = await get_graph().ainvoke(Command(resume=resume_value), config)
    await summarizer.maybe_schedule_summary(conversation_id)
    return {"conversation_id": conversation_id, "state": final,
            "interrupt": _interrupt_payload(final)}


async def _stream_events(cid: int, stream_source) -> AsyncIterator[dict]:
    """astream 多模式 → 事件 dict。stream_source 为 _graph_input(...)(新一轮)或 Command(resume=...)(续跑)。
    遇 interrupt(updates 块含 __interrupt__,Task 1 冒烟钉死)→ 吐 interrupt 事件并结束本次流
    (前端点选后走 /api/actions/resume 续流)。

    Args:
        cid: 会话 id(充当 LangGraph 的 thread_id;中断事件也带它出去,供前端续跑寻址)。
        stream_source: 图的启动输入——新一轮传 _graph_input(...) 的 State 字典,续跑传 Command(resume=...)。

    Returns:
        标准事件的异步流,依次可能是 delta/tool/citations/interrupt/actions,最后必有 done(中断除外)。
        例:{'type': 'delta', 'text': '支持…'} → {'type': 'tool', 'name': 'query_order'}
          → {'type': 'done', 'conversation_id': 7}
    """
    # LangGraph 的运行配置:thread_id = 会话 id(checkpointer 按它读写 State 抽屉);
    # langfuse_session_id 同值,让同一会话多轮在 Langfuse 界面串成一组(ch09 可观测)
    config = {"configurable": {"thread_id": str(cid)},
              "metadata": {"langfuse_session_id": str(cid)}}
    # 攒各节点产出的快捷操作按钮,流末尾统一发(不打断打字机)
    actions: list = []
    # 启动整张图并双频道监听:
    #   "messages" 频道 = LLM 每生成一小段文字就吐 (消息对象, 元数据)
    #   "updates"  频道 = 每个节点跑完就吐 {节点名: 该节点写进 State 的内容}
    async for mode, chunk in get_graph().astream(
        stream_source, config, stream_mode=["messages", "updates"],
    ):
        # ── 频道 1:模型的文字流(打字机原料)──
        if mode == "messages":
            # chunk 是二元组:(消息对象, 元数据);元数据的 langgraph_node 说明这段字出自哪个节点
            msg, meta = chunk
            # 只放行 main_agent(正式回答的节点)的输出:意图分类/摘要等节点内部也调 LLM,
            # 它们的 token 是后台自言自语,发出去会把中间过程漏给用户
            if meta.get("langgraph_node") in ANSWER_NODES:
                # 取出这段文字(非字符串视为空);空段不发
                text = msg.content if isinstance(msg.content, str) else ""
                if text:
                    # 发文字增量事件,前端追加进气泡 = 打字机效果
                    # 例:{'type': 'delta', 'text': '支持 65W 快充'}
                    yield {"type": "delta", "text": text}
        # ── 频道 2:节点完工报告 ──
        elif mode == "updates":
            # 图要求人工介入(如建工单前确认):updates 里出现 __interrupt__ 特殊键
            if "__interrupt__" in chunk:
                # 取中断负载(内含 type 及随带数据),转成 interrupt 事件
                payload = chunk["__interrupt__"][0].value
                # 带上 conversation_id:中断时不发 done 帧,前端要靠这个才知道续跑用哪个会话。
                # ch08:负载按中断类型透传(select_order 带 orders,confirm_ticket 带 preview),
                # 前端按 kind 分发。
                ev = {"type": "interrupt", "kind": payload.get("type", ""), "conversation_id": cid}
                # 负载里的随带数据(select_order 的可选订单列表 / confirm_ticket 的工单预览)原样挂上
                for k in ("orders", "preview"):
                    if payload.get(k) is not None:
                        ev[k] = payload[k]
                # 发中断事件
                yield ev
                # 图停在此处等用户点选,本流没有后续事件了,直接收工(不发 done)
                return
            # 正常情况:chunk 是 {节点名: 更新内容},逐个节点检查
            for node, upd in chunk.items():
                # 更新内容不是字典的(如直接返回值的节点)跳过
                if not isinstance(upd, dict):
                    continue
                # 兜底三兄弟的脚本话术一次成型,不走流式 —— 从 updates 里整段取出当一条 delta 发
                # 例:节点 script_reply 写了 answer='我暂时还不会回答这个…' → 原样发一条 delta
                if node in DETERMINISTIC_ANSWER_NODES and upd.get("answer"):
                    yield {"type": "delta", "text": upd["answer"]}
                # 检索类节点产出了引用清单 → 发 citations 事件(前端展示"来源")
                if node in CITATION_NODES and upd.get("citations"):
                    yield {"type": "citations", "items": upd["citations"]}
                # 工具执行节点完工:它的更新里 messages 带着本次工具的结果消息(带工具名)
                if node == "agent_tools":
                    for m in upd.get("messages", []):
                        # 从消息上取工具名
                        name = getattr(m, "name", None)
                        # submit_refund 仍是「拦成前端表单」的合成消息,不发工具帧;
                        # create_ticket ch08 起确认后真执行,照常发帧
                        if name and name != "submit_refund":
                            # 发工具事件,前端显示"正在查询订单…"这类过程提示
                            # 例:{'type': 'tool', 'name': 'query_order'}
                            yield {"type": "tool", "name": name}
                # 各节点写的快捷操作按钮先攒着,流末尾统一发(避免中途打断打字机)
                if upd.get("suggested_actions"):
                    actions.extend(upd["suggested_actions"])
    # 整轮跑完:攒到的按钮去重后统一发一条 actions 事件(没有按钮则跳过)
    if actions:
        yield {"type": "actions", "items": dedup_actions(actions)}
    # 收尾帧:done 带会话 id 回传(首轮新建会话后,前端记住它,后续轮带上实现多轮)
    yield {"type": "done", "conversation_id": cid}


async def stream_turn(user_id, message, conversation_id) -> AsyncIterator[dict]:
    """流式:落 user 消息 → astream 多模式 → 事件 dict(供 /api/chat 转 SSE)。

    Args:
        user_id: 用户标识(新用户则连带建新会话)。
        message: 用户本轮的原话。
        conversation_id: 会话 id;None 表示新建会话,非空则续接该会话(不存在抛 ConversationNotFound)。

    Returns:
        事件字典的异步流,逐个 yield 给 /api/chat 转 SSE 帧。
        例:{'type': 'delta', 'text': '退'} / {'type': 'tool', 'name': 'query_order'}
          / {'type': 'done', 'conversation_id': 7}
    """
    # 确保会话存在:conversation_id 为空就建新会话并返回新 id;非空则校验存在并取回
    # 该会话的上下文管理三件套(summary=摘要, upto/layer1=分层边界,ch07 的记忆机制)
    # 例:首轮 → cid=7(新建), summary=None, upto=0, layer1=0;续轮 → cid=7 带着已有边界
    cid, summary, upto, layer1 = await _ensure_conversation(user_id, conversation_id)
    # 把用户这句话写进 MySQL 表, messages(role='user'),拿到这条消息的自增 id
    # 聊天记录就这样逐轮积累 —— ch03 挖知识的原料就是这里存下的对话
    # 例:msg_id = 15
    msg_id = await repository.append_message(cid, "user", content=message)
    # 组装图的输入(用户 id/消息/会话 id/消息 id/上下文三件套打包),驱动整张 LangGraph 图跑一轮,
    # 图每产出一个事件(文字增量/工具调用/引用/done)就 yield 一个给上层的 /api/chat 转 SSE
    # 例:ev = {'type': 'delta', 'text': '退'} → {'type': 'tool', 'name': 'query_order'} → … → done
    async for ev in _stream_events(
            # graph_input: {"messages": [HumanMessage(message, id=f"db-{msg_id}")], "user_id": user_id,"conversation_id": cid, "steps": 0, "tokens_used": 0,"answer": "", "suggested_actions": [], "evidence": "",...}
            cid, _graph_input(user_id, message, cid, msg_id, summary, upto, layer1)):
        yield ev
    # 轮末结算分层:层 1(原文区)超预算就把分层边界后挪一批,老对话降级进摘要区(ch07)
    # state 传 None:流式路径拿不到终态,settle_layers 内部自己去 checkpointer 取
    await settle_layers(cid, None, upto, layer1)   # 流式拿不到终态,内部自取
    # 判断这轮结束后对话够不够长、该不该做分段摘要;该做就后台异步跑,不阻塞当前响应
    await summarizer.maybe_schedule_summary(cid)   # ch07 流吐完再触发(后台跑,不阻塞)


async def stream_resume(conversation_id: int, resume_value) -> AsyncIterator[dict]:
    """前端点选订单后续跑同一会话的暂停流(Command(resume) 续 astream,事件与 stream_turn 同构)。"""
    if await repository.get_conversation(conversation_id) is None:
        raise ConversationNotFound(conversation_id)
    async for ev in _stream_events(conversation_id, Command(resume=resume_value)):
        yield ev
    await summarizer.maybe_schedule_summary(conversation_id)
