"""CLI:把 data/kb/*.md 切块写入 knowledge_chunks(pending)。之后跑 vectorize_kb.py。
运行:PYTHONPATH=. uv run python scripts/build_kb.py(或在录入页 /kb 上按「离线建库」)"""
import asyncio

from app.db import repository
from app.db.base import engine
from app.kb import documents, dualwrite
from app.kb.sources import KB_DIR, SOURCE_TYPES as DOCS


async def main() -> None:
    """把 data/kb/ 登记的全部 md 文档切块,写进 MySQL 表 knowledge_chunks(状态 pending)。

    只写 MySQL,不做嵌入;下一步跑 scripts/vectorize_kb.py 向量化进 Milvus。
    清库后首跑输出:每文件一行块数 + 总数,例:「✅ 建库(pending):共 52 块」。
    """
    # 幂等守卫:先数 MySQL 表 knowledge_chunks 里 content_type 属于 SOURCE_TYPES 值集合的行已有多少条
    # DOCS 是 sources.py 里 SOURCE_TYPES 的别名,值集合 = {'faq', 'policy', 'manual', 'spec'}
    existing = await repository.count_chunks_by_content_types(set(DOCS.values()))
    # 文档块的插入不是幂等操作,重跑会把同一批文档再插一遍
    if existing:
        # 打印已有块数并直接返回;想重建得先 make kb-reset 清库再回来跑
        # 例:⚠️ 已存在 52 条文档块,跳过以防重复插入。重建请先: make kb-reset
        print(f"⚠️ 已存在 {existing} 条文档块,跳过以防重复插入。重建请先: make kb-reset")
        return
    # 累计计数器:SOURCE_TYPES 全部文件的切块数加总
    # 例:6 份 md 全部切完 = 52
    total = 0
    # 按 SOURCE_TYPES 逐个取出 (文件名键, 内容类型值)
    # 例:('member-benefits.md', 'policy') / ('product-faq.md', 'faq') / ('after-sales-manual.md', 'manual')
    for fname, ctype in DOCS.items():
        # 读出这份 md 的全文(KB_DIR = 项目根/data/kb,由 sources.py 定位)
        md = (KB_DIR / fname).read_text(encoding="utf-8")
        # 切块:第一刀按标题,第二刀切大小(表格走每块重贴表头的旁路)
        # 例:member-benefits.md → 3 个 Chunk;after-sales-manual.md → 8 个
        chunks = documents.build_chunks(md, content_type=ctype)
        # 整批写进 MySQL 表 knowledge_chunks,状态 pending(还没向量化),返回每块的自增 id
        # 例:清库后首跑这一批 ids = [1, 2, 3]
        ids = await dualwrite.write_pending(chunks)
        # 累加本文件的块数
        total += len(ids)
        # 打印本文件的进度行
        # 例:member-benefits.md: 3 块
        print(f"  {fname}: {len(ids)} 块")
    # 全部完成:汇报总块数;此刻只进了 MySQL,Milvus 还没有它们
    # 例:✅ 建库(pending):共 52 块。下一步:scripts/vectorize_kb.py
    print(f"✅ 建库(pending):共 {total} 块。下一步:scripts/vectorize_kb.py")
    # 关掉数据库连接池:脚本是跑完就退的一次性任务,主动释放全局异步引擎的连接
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
