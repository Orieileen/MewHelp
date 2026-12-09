from dataclasses import dataclass

from app.kb import chunking

# 关键条款信号词:ch09 置信度闸用,出现在标题或正文开头 → 这块算「关键条款」
_KEY_TERMS = ("退款", "退货", "时效", "运费", "邮费", "费用", "保修", "赔偿", "期限", "包邮")

# ch09 起跨模块复用(confidence 关键条款信号 / review 写回打标),导出公共名
KEY_TERMS = _KEY_TERMS


@dataclass
class Chunk:
    """一个知识块 = 入库的最小检索单位,嵌入/检索/展示都围绕 questions 和 answer 两个字段。"""

    # 分类:上级标题路径(如「会员权益」)
    category: str
    # 问题面:最细一级标题(如「积分怎么攒」),标题天然像用户会问的问题
    questions: str
    # 答案面:块正文本体
    answer: str
    # 完整标题路径(如「会员权益 / 积分怎么攒」),证据展示时给用户看
    section_path: str
    # 文档类型('政策'/'手册',sources.py 定义文件→类型的映射)
    content_type: str
    # 是否关键条款(0/1):ch09 置信度信号,关键条款类问题对证据要求更高
    is_key_clause: int = 0


def _is_key(title: str, body: str) -> int:
    # 只看「标题 + 正文前 40 字」:关键词一般出现在块的开头
    head = title + body[:40]
    # 任一关键词出现 → 1,否则 0
    return int(any(t in head for t in _KEY_TERMS))


# ch09 起跨模块复用(审核写回打关键条款标),导出公共名
is_key = _is_key


def build_chunks(
    # md:一篇 markdown 全文;content_type:这篇文档的类型
    md: str, content_type: str,
    # 三个默认值是生产口径:普通块 ≤400 字 / 块间重叠 60 字 / 表格每块最多 10 行数据
    chunk_size: int = 400, overlap: int = 60, table_max_rows: int = 10,
) -> list[Chunk]:
    # 返回:入库用的知识块列表,一个元素 = 一个可检索单位
    out: list[Chunk] = []

    # ═══ 第一刀:按标题切 ═══
    # 沿 #~#### 标题把 md 切成若干 section:
    #   sec.page_content = '电子类商品保修 12 个月,自签收日起算…'   正文(标题行已剥走)
    #   sec.metadata     = {'h1': '售后手册', 'h2': '保修说明'}      完整标题路径
    for sec in chunking.split_sections(md):

        # 列表推导:按 h1→h4 层级取出存在的标题
        # path         = ['售后手册', '保修说明', ...]     list[str] 按层级摊平的标题
        path = [sec.metadata[k] for k in ("h1", "h2", "h3", "h4") if sec.metadata.get(k)]

        # 拼成路径字符串,证据展示时给用户看
        # section_path = '售后手册 / 保修说明'         str 完整路径
        section_path = " / ".join(path)

        # questions 用最细一级标题(最像用户会问的问题);无标题时退回类型名
        # title        = '保修说明'                    str = path[-1] 最细一级 → questions
        title = path[-1] if path else content_type

        # category:政策/手册用上级标题路径;顶层无上级则用 content_type
        # category     = '售后手册'                    str = path[:-1] 的 join → 分类
        category = " / ".join(path[:-1]) if len(path) > 1 else (path[0] if path else content_type)

        # 本 section 的正文(表格 section 的 body 就是表格行)
        # body         = '电子类商品保修 12 个月,自…' str 正文原文
        body = sec.page_content.strip()

        # 只有标题没正文的空 section,直接跳过,回 for 取下一个
        if not body:
            continue

        # ═══ 第二刀:切到嵌入友好的大小 ═══
        # 分流:正文是 markdown 表格吗?(某行 | 开头,且下一行是 |---|---| 分隔行)
        # 例:「常见问题处理时限」这一节 → True,走表格旁路;「保修说明」这一节 → False,走普通文本
        if chunking.is_table_block(body):

            # 表格旁路:数据行 >10 就按 10 行一组切,且【每块重贴表头】——
            # 不然后面的块是没列名的裸数据,模型读不懂
            # 例:「常见问题处理时限」12 行数据,table_max_rows=10 → 切成 2 块
            # pieces = [
            #   '| 问题类型 | 首次响应 | 处理时限 |\n| --- | --- | --- |\n| 退款 | 2 小时 | 3 个工作日 |\n…',
            #   '| 问题类型 | 首次响应 | 处理时限 |\n| --- | --- | --- |\n| 缺货补发 | 2 小时 | 5 个工作日 |\n…',
            # ]                                   list[str] 每块都自带表头两行
            pieces = chunking.split_table_rows(body, table_max_rows)
        else:

            # 递归降级刀:段落(\n\n)→ 换行(\n)→ 句末标点(。!?)→ 逗号 → 逐字,
            # 只切超过 chunk_size 的段;overlap 故意传 0——库自带的字符级重叠刀口随机,会切出半句话
            # 例:「会员等级」这一节 171 字,chunk_size=80 → 切成 3 块
            # base = [
            #   '会员分普通、银卡、金卡三档,按累计消费自动升级,…\n累计消费 1000 元起升银卡,…',
            #   '银卡享商品 9 折,金卡享商品 95 折并额外获赠一张店铺券。\n金卡会员每月享 3 次免运费,…',
            #   '金卡会员生日当月可领取猫罐头礼盒一份,需在会员中心手动领取,过期不补发。',
            # ]                                   list[str] 块与块之间不重叠
            base = chunking.recursive_split(body, chunk_size, chunk_overlap=0)

            # 句子级重叠:每个块(除第一块)开头拼上上一块尾部 ≤60 字的完整句
            # 例:overlap=30 → 第 2 块开头带上了第 1 块最后一句
            # pieces = [
            #   '会员分普通、银卡、金卡三档,…\n累计消费 1000 元起升银卡,…',                 同 base[0]
            #   '累计消费 1000 元起升银卡,…。银卡享商品 9 折,…',                        ← 前一句被带了过来
            #   '\n金卡会员每月享 3 次免运费,…。金卡会员生日当月可领取猫罐头礼盒一份,…',     ← 同上
            # ]                                   list[str] 块 2、3 比原块长
            pieces = chunking.apply_sentence_overlap(base, overlap)

        # ═══ 包装:piece → Chunk ═══
        # questions=标题当「问题面」,answer=块正当「答案面」
        # 例:piece = '电子类商品保修 12 个月,自签收日起算;人为损坏不在保修范围。'  →  下面一个 Chunk
        for piece in pieces:

            # is_key_clause:标题+正文前 40 字含关键词(退款/运费/…)→ 1,ch09 置信度闸的信号
            # 例:title='保修说明' + piece 开头 → 含「保修」→ is_key_clause=1
            out.append(Chunk(
                category=category, questions=title, answer=piece,
                section_path=section_path, content_type=content_type,
                is_key_clause=_is_key(title, piece),
            ))

    # 这些 Chunk 随后交给 dualwrite:批量 embed_texts 嵌入,
    # 双写 MySQL(存原文)+ Milvus(存向量)——检索的「库」就是它们
    return out
