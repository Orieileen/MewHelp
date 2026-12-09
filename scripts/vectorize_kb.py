"""CLI:把 knowledge_chunks 里 pending 的块向量化写入 Milvus(幂等可重跑)。
运行:PYTHONPATH=. uv run python scripts/vectorize_kb.py"""
import asyncio

from app.db.base import engine
from app.kb import dualwrite, milvus_client


async def main() -> None:
    """把表 knowledge_chunks 里状态 pending 的块嵌入并写入 Milvus 集合 knowledge。

    只处理 pending:向量化到一半崩了,重跑本脚本只补还没处理的块,已 done 的不动。
    """
    # 拿 Milvus 客户端(进程内单例,连 settings.milvus_uri 即 localhost:19530)
    # 这一步只建连接对象,连不上 Milvus 不会立刻报错,要到真正执行调用时才抛
    client = milvus_client.get_client()
    # 保证集合 knowledge 存在并已加载进内存:没有就按 1024 维 dense + BM25 Function 建表建索引
    # 例:清库后首跑 = 建表;之后每次跑 = 查一眼已存在、直接加载
    milvus_client.ensure_collection(client)
    # 干活的全部在这里:捞 pending → 每批 64 条 → embed_texts 嵌入 → upsert 进 Milvus
    #   → 逐批回填 MySQL status=done → 全部完成 flush 刷盘;返回本轮处理的块数
    # 例:首跑(52 条 pending)返回 52;崩溃后重跑只捡剩余 pending,返回变小的数
    n = await dualwrite.vectorize_pending(client)
    # 汇报两个口径的数供对账:n = 本轮处理的块数,count = Milvus 集合当前总行数
    # 例:清库后首跑两个数相等(52 = 52);增量跑时 n < count
    # 例:✅ 本次向量化 52 块;Milvus 现有 52 条
    print(f"✅ 本次向量化 {n} 块;Milvus 现有 {milvus_client.count(client)} 条")
    # 关掉数据库连接池:回填状态那步用过 MySQL(engine),脚本跑完主动释放
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
