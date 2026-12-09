import logging
from datetime import datetime

from pydantic import BaseModel, Field

from app.db.models import QaExtractionStaging

logger = logging.getLogger(__name__)

from app.core.llm import get_chat_model
from app.core.prompts import MINING_PROMPT
from app.db import repository
from app.kb import dedup


class QaPair(BaseModel):
    question: str
    answer: str


class QaExtraction(BaseModel):
    """LLM 结构化输出 schema:用两个并列标量数组一一对应。
    实测 glm-5.2 的 anthropic 兼容上游对嵌套对象数组(list[对象])的工具 schema 会 502,
    标量 list[str] 正常,故不用 list[QaPair],改并列数组规避。"""

    questions: list[str] = Field(
        default_factory=list, description="问法列表,与 answers 一一对应;无可复用问答则为空"
    )
    answers: list[str] = Field(
        default_factory=list, description="答案列表,与 questions 一一对应"
    )


async def extract_qa(conversation_texts: list[str], model=None) -> list[QaPair]:
    model = model or get_chat_model()
    chain = MINING_PROMPT | model.with_structured_output(QaExtraction)
    result: QaExtraction = await chain.ainvoke(
        {"conversations": "\n---\n".join(conversation_texts)}
    )
    qs, ans = result.questions, result.answers
    if len(qs) != len(ans):
        # 并列数组本应一一对应;长度不一致(模型偶发)按较短对齐,记警告不静默错位
        logger.warning("挖知识并列数组长度不一致 questions=%d answers=%d,按较短对齐", len(qs), len(ans))
    n = min(len(qs), len(ans))
    return [QaPair(question=qs[i], answer=ans[i]) for i in range(n)]


async def _load_conversation_texts() -> list[tuple[str, str]]:
    """返回 [(source_ref, 对话文本)];对话文本由该会话的 user/assistant 消息拼成。

    Args:
        无参数;数据来自 MySQL 表 conversations 和 messages(repository 层查好配对)。

    Returns:
        [(source_ref, 对话文本), ...],每个有内容的会话一项。
        例:[('conv:1', 'user: 你们发货一般多久啊\\nassistant: 现货商品付款后 48 小时内发货,…'),
            ('conv:2', 'user: 满多少包邮\\nassistant: 单笔订单满 99 元包邮,…')]
    """
    # 捞全部会话,每个带按发送顺序排好的消息列表(repository.list_conversations_with_messages)
    # 例:convs = [(1, [Message(role='user',…), Message(role='assistant',…)]), (2, […])],其中1和2是数据表主键ID
    convs = await repository.list_conversations_with_messages()
    # 收集结果:每项是 (来源标记字符串, 拼好的对话文本) 二元组
    out: list[tuple[str, str]] = []
    # 逐个会话处理:conv_id 是会话表 id,msgs 是该会话的消息行列表
    for conv_id, msgs in convs:
        # 把每条消息拼成 '角色: 内容' 一行;if m.content 跳过空消息(空内容会拼出没有信息量的行)
        # 例:lines = ['user: 你们发货一般多久啊', 'assistant: 现货商品付款后 48 小时内发货,…']
        lines = [f"{m.role}: {m.content}" for m in msgs if m.content]
        # 空会话(没有任何消息)不产出条目 —— 没有内容的对话没法抽问答
        if lines:
            # 打包:来源标记 = 'conv:' 加会话 id(后续写暂存表 source_ref 列的值);
            # 文本 = 多行用换行连接,喂给 LLM 时保持对话的先后形态
            # 例:('conv:1', 'user: 你们发货一般多久啊\nassistant: 现货商品付款后 48 小时内发货,…')
            out.append((f"conv:{conv_id}", "\n".join(lines)))
    # 返回全部有内容的会话
    # 例:两个种子会话 → 长度 2 的列表
    return out


async def mine(batch_size: int = 20, model=None) -> dict:
    """可重跑 job:从历史对话挖问答对,分批抽取、去重打标后停在暂存表等人审。

    不直接写 knowledge_chunks:抽出来的问答对是模型从聊天记录里归纳的,客服当时那句
    回答可能只对那一单成立,可能带着具体订单号和收货地址,也可能只是一句「稍等我帮您看看」。
    这种东西进了库,之后每次检索都可能被捞出来当依据。所以挖完就停,人在 /kb 页面
    「对话挖知识」那张卡片上逐条采纳或弃用,采纳的才入库(见 app/api/kb.py 的 staging 两个端点)。

    Args:
        batch_size: 每批一起交给模型的会话条数,默认 20。
        model: 抽取用的模型;None 表示用 .env 里 CHAT_* 那组配置的聊天模型。

    Returns:
        {sources, extracted, kept, discarded}:会话条数、本批抽到的问答数、去重保留数、丢弃数。
        例:{'sources': 2, 'extracted': 3, 'kept': 1, 'discarded': 2}
    """
    # 捞出全部带消息的会话,每个会话拼成一段文字,来源标记是 conv: 加会话 id (conversation)
    # sources = [('conv:1', 'user: 你们发货一般多久啊\nassistant: 现货商品付款后 48 小时内发货,…'),
    #            ('conv:2', 'user: 满多少包邮\nassistant: 单笔订单满 99 元包邮,…')]
    sources = await _load_conversation_texts()
    # 生成这一轮的批次号:mine- 加当前时间(年月日时分秒),本轮写进暂存表的行都带这个号
    # batch_no = 'mine-20261125175401'
    batch_no = datetime.now().strftime("mine-%Y%m%d%H%M%S")
    # start 是每批第一条会话在 sources 里的下标,range 按步长 batch_size 把会话切成批
    # 例:2 条会话、batch_size=20 → 只有 1 批,start 取 0
    for start in range(0, len(sources), batch_size):
        # 取出这一批会话
        # batch = [('conv:1', 'user: 你们发货一般多久啊\nassistant: …'), ('conv:2', 'user: 满多少包邮\nassistant: …')]
        batch = sources[start:start + batch_size]
        # 让模型把这批会话(batch)拼成一段文字读一遍,抽出问答对
        # pairs = [QaPair(question='发货时效多久', answer='现货商品付款后 48 小时内发货,…'), …]
        # (示例问答对取自种子对话原文,用的是确定性的替身模型;真实 glm-5.3 对这两条
        #  种子对话按提示词里「不要硬抽」的标准判了 0 条,返回了空列表)
        pairs: list[QaPair] = await extract_qa([t for _, t in batch], model=model)
        # 逐条把问答对写进数据库暂存表 qa_extraction_staging,状态是表默认的 extracted,让人到前端后台去审核
        for p in pairs:
            # 来源标记整批只能记第一条会话的(conv:1):模型看到的是拼接后的一整段文字,
            # 分不清每条问答出自哪个会话
            await repository.insert_staging(batch_no, batch[0][0], p.question, p.answer)
    # 取回状态还是 extracted 的暂存行,只留 batch_no 等于本轮的
    # 暂存表是多轮共用的,里面可能留着以前运行没处理完的 extracted 行,不按批次号圈定会把它们卷进来
    # staged = [QaExtractionStaging(id=1, batch_no='mine-20261125175401', source_ref='conv:1',
    #           question='发货时效多久', answer='现货商品付款后 48 小时内发货,…', status='extracted',...),...]
    staged: list[QaExtractionStaging] = [s for s in await repository.list_staging_by_status("extracted") if s.batch_no == batch_no]
    # 取知识库全部已有问法(knowledge_chunks 表的 questions 列),去重时连旧账一起查
    # existing = ['退货政策是什么', '如何申请退款', '换货流程怎么走', '发货时效多久', …]
    existing: list[str] = await repository.list_all_questions()
    # 去重:和知识库已有的问法清单、本批内重复的、问法是空的,都进 discarded
    # 例:'发货时效多久' 撞上知识库旧问法进 discarded;'满多少包邮？' 和本批 '满多少包邮' 重复进 discarded
    kept, discarded = dedup.dedupe(staged, existing)
    # dedupe后的行状态extracted改成 kept,出现在 /kb 页的待审卡片上
    await repository.set_staging_status([s.id for s in kept], "kept")
    # 丢弃的行状态改成 discarded,留在表里留痕,不再出现在待审卡片上
    await repository.set_staging_status([s.id for s in discarded], "discarded")
    # 返回各阶段条数;kept 停在暂存表,入库由人工在 /kb 页点采纳触发(app/api/kb.py 的采纳端点)
    # 例:{'sources': 2, 'extracted': 3, 'kept': 1, 'discarded': 2}
    return {"sources": len(sources), "extracted": len(staged),
            "kept": len(kept), "discarded": len(discarded)}
