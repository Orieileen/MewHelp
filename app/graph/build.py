from langgraph.graph import END, START, StateGraph

from app.graph import nodes
from app.graph.routing import confidence_gate, route_by_intent, should_continue
from app.graph.state import ConversationState


def _builder() -> StateGraph:
    """组装整张客服对话图(未编译):12 个节点 + 3 个条件边 + 固定边接线。

    架构 = Workflow + Agent 混合:主干道(消解→意图→分流)、退款子流程、置信度闸
    都是确定性编排(该走的路锁死);只有 main_agent ⇄ agent_tools 是模型自主的 ReAct 环。

    Returns:
        接好线但未编译的 StateGraph;compile(checkpointer=…) 后才是可运行的图(见 build_graph)。
    """
    # 建图第一步:声明这张图共享的便签板是 ConversationState(所有节点读写它传递数据)
    b = StateGraph(ConversationState)
    # 节点
    # 登记工人:把 12 个节点函数挂上名字(此刻只是注册,接线在下面;不接线不会被执行)
    # 指代消解:多轮对话里把"它/这个"补全成完整问句
    b.add_node("resolve_reference", nodes.resolve_reference)
    # 意图分类:大模型判九类意图 + 置信度,写进 State 的 intent 字段
    b.add_node("classify_intent", nodes.classify_intent)
    # 知识检索:走 search_knowledge 混合精排 + Query 理解 + 算置信度(❻ 学过的整条检索子流水线)
    b.add_node("retrieve_knowledge", nodes.retrieve_knowledge)
    b.add_node("confidence_check", nodes.confidence_check)  # 实体节点(trace 门控);判断在其后条件边
    # 主力 Agent:ReAct 环的"思考"端——决定调工具还是直接回答(唯一的自由裁量点)
    b.add_node("main_agent", nodes.main_agent)
    # 工具执行:main_agent 要调工具时,由它统一执行并把结果回灌 State
    b.add_node("agent_tools", nodes.agent_tools)
    # 兜底三兄弟(零模型或轻模型,确定性出口):
    b.add_node("complaint_reply", nodes.complaint_reply)  # 投诉 → 安抚话术 + 转人工/建工单按钮
    b.add_node("script_reply", nodes.script_reply)        # 闲聊/其他 → 引导话术
    b.add_node("fallback_reply", nodes.fallback_reply)    # 证据弱 → 兜底话术 + 问题落池
    # 退款子流程两站:
    b.add_node("fetch_order", nodes.fetch_order)          # 从用户话里抽订单号并查真实订单
    b.add_node("retrieve_policy", nodes.retrieve_policy)  # Query 扩写 3 条,强制检索退换货政策
    # 收尾:写追踪日志(Langfuse trace 收口)
    b.add_node("log", nodes.log_node)

    # 骨架:消解 → 意图 → 分流
    # 固定边:图从 START 出发,第一站必是指代消解
    b.add_edge(START, "resolve_reference")
    # 固定边:消解完必进意图分类
    b.add_edge("resolve_reference", "classify_intent")
    # 条件边(五岔路口):意图分类完,route_by_intent 读 State.intent 查 INTENT_TO_ROUTE 字典选路
    # 映射表的键 = 判定函数可能的返回值,值 = 对应的下一站节点名
    b.add_conditional_edges("classify_intent", route_by_intent, {
        "escalate": "complaint_reply",
        "fallback_script": "script_reply",
        "knowledge": "retrieve_knowledge",
        "refund_flow": "fetch_order",
        "business": "main_agent",
    })
    # 退款子流程确定性链:取单 → 检索政策 → 交主力 Agent 判能不能退
    # 两个固定边把步骤锁死:退款问题必经"真实订单数据 + 政策证据",模型不能跳步直接回答
    b.add_edge("fetch_order", "retrieve_policy")
    b.add_edge("retrieve_policy", "main_agent")
    # 知识路:检索 → 生成前证据闸
    # 固定边:知识咨询检索完必过置信度检查
    b.add_edge("retrieve_knowledge", "confidence_check")
    # 条件边(置信度闸):confidence_gate 比较 State.evidence_confidence 与阈值 0.30
    # 证据够强 → 放行 main_agent;太弱 → 拒答兜底(问题落池给数据飞轮)
    b.add_conditional_edges("confidence_check", confidence_gate, {
        "strong": "main_agent",
        "weak": "fallback_reply",
    })
    # 主力 Agent ReAct 环
    # 条件边(环的开关):should_continue 看 main_agent 这轮想不想调工具
    b.add_conditional_edges("main_agent", should_continue, {
        "continue": "agent_tools",
        "stop": "log",
    })
    # 环的回边:工具执行完回到 main_agent 再思考 —— 这条回边构成整张图唯一的循环(ReAct 环)
    b.add_edge("agent_tools", "main_agent")
    # 确定性出口 → 日志 → END
    # 三个兜底出口汇入日志节点(所有路径的收口,留痕可查)
    b.add_edge("complaint_reply", "log")
    b.add_edge("script_reply", "log")
    b.add_edge("fallback_reply", "log")
    # main_agent 决定停止时同样进日志;日志是进入终点的唯一入口
    b.add_edge("log", END)
    # 接线完毕,交回给 build_graph 去 compile(编译时传入 checkpointer 才有会话记忆)
    return b


def build_graph(checkpointer=None):
    return _builder().compile(checkpointer=checkpointer)
