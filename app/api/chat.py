import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import SQLAlchemyError

from app.graph import runtime
from app.schemas.chat import ChatRequest

logger = logging.getLogger(__name__)
router = APIRouter()


def _sse(payload: dict) -> str:
    """把一个事件字典打包成 SSE 的一帧:一行 data: 字段加两个换行(空行=事件边界)。

    Args:
        payload: 事件内容。
            例:{"delta": "退"} / {"event": "tool", "name": "query_order"} / {"event": "done", "conversation_id": 7}

    Returns:
        一帧完整的 SSE 文本。
        例:'data: {"delta": "退"}\\n\\n' —— ensure_ascii=False 让中文原样输出,前端直接可读
    """
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _sse_error(message: str) -> AsyncIterator[str]:
    """打包一个错误事件:先发 event: error 类型行(前端据此弹错),再发 data 行(带兜底话)。

    Args:
        message: 给用户看的错误说明。
            例:"数据库暂时不可用,请稍后重试"

    Returns:
        两帧 SSE 文本的生成器。
        例:yield 'event: error\\n' 后 yield 'data: {"message": "会话不存在"}\\n\\n'
    """
    yield "event: error\n"
    yield _sse({"message": message})


@router.post("/api/chat")
async def chat(req: ChatRequest):
    """聊天主入口:把一轮对话按 SSE 流式推给前端(打字机效果)。

    事件流五种类型(tool / delta / citations / interrupt / actions)外加收尾帧 data: [DONE];
    出错时不改 HTTP 状态码(SSE 的响应头随首帧已发出),改发 event: error 帧告知前端。
    """
    # 定义流式生成器:整个回答过程边跑边 yield 事件帧,StreamingResponse 每收到一帧立刻发给浏览器
    async def event_stream() -> AsyncIterator[str]:
        try:
            # 把这一轮交给 LangGraph 跑:落 user 消息 → astream 驱动整张图 → 逐个产出事件字典
            # 例:ev = {"type": "delta", "text": "退"} / {"type": "tool", "name": "query_order"}
            #     / {"type": "citations", "items": […]} / {"type": "interrupt", …} / {"type": "done", …}
            async for ev in runtime.stream_turn(req.user_id, req.message, req.conversation_id):
                # 工具调用事件:模型决定调哪个工具,前端显示"正在查询订单…"这类过程提示
                if ev["type"] == "tool":
                    yield _sse({"event": "tool", "name": ev["name"]}) 
                # 文字增量事件:回答的一个片段,前端把它追加到气泡里 = 打字机效果
                elif ev["type"] == "delta":
                    yield _sse({"delta": ev["text"]})
                # 引用事件:回答依据的知识块清单(section_path 等),前端展示"来源"
                elif ev["type"] == "citations":
                    yield _sse({"event": "citations", "items": ev["items"]})
                # 中断事件(ch08):需要用户确认的事项(选订单/确认工单预览),负载原样透传,
                # 前端按 kind 分发渲染成点选界面;用户点选后走 /api/actions/resume 续跑
                elif ev["type"] == "interrupt":
                    yield _sse({"event": "interrupt",
                                **{k: v for k, v in ev.items() if k != "type"}})
                # 动作事件:给用户的快捷操作按钮(如"转人工")
                elif ev["type"] == "actions":
                    yield _sse({"event": "actions", "items": ev["items"]})
                # 收尾事件:回传会话 id(首轮新建会话后,前端记住它,后续轮带上实现多轮)
                elif ev["type"] == "done":
                    yield _sse({"event": "done", "conversation_id": ev["conversation_id"]})
        # 三类异常按口径翻译成 SSE 错误帧;SSE 响应头已随首帧发出,状态码改不了,只能帧内报错
        except runtime.ConversationNotFound:
            # 会话 id 不存在(前端传了个库里没有的 conversation_id)
            for f in _sse_error("会话不存在"):
                yield f
            return
        except SQLAlchemyError:
            # 数据库故障:记全栈日志,对外给统一兜底话,不漏内部细节
            logger.exception("数据库错误 user_id=%s", req.user_id)
            for f in _sse_error("数据库暂时不可用,请稍后重试"):
                yield f
            return
        except Exception:
            # 其余一切(模型超时/图执行失败等):同上,兜底话 + 日志留全栈
            logger.exception("图编排失败 user_id=%s", req.user_id)
            for f in _sse_error("上游模型暂时不可用,请稍后重试"):
                yield f
            return
        # 正常收尾帧:[DONE] 是前端结束读取的信号(前端按帧解析,见 kb.html 同款逻辑)
        yield "data: [DONE]\n\n"

    # 把生成器交给 StreamingResponse,media_type 声明 SSE 协议(浏览器/前端按此解析)
    return StreamingResponse(event_stream(), media_type="text/event-stream")
