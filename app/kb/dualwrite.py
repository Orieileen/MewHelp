from app.core import embeddings
from app.db import repository
from app.kb import milvus_client
from app.kb.documents import Chunk


async def write_pending(chunks: list[Chunk]) -> list[int]:
    """把一批知识块按顺序逐个插入 MySQL 表 knowledge_chunks,并让相邻两块用 id 互相指向。

    插入的行 vectorize_status 都是 pending(还没向量化)。
    只有同一次调用传进来的块会互相指向:第一个块没有前一块,最后一个块没有后一块。

    Args:
        chunks: 同一批知识块,列表里的顺序就是它们在原文里的先后顺序。
            例:build_chunks 对 data/kb/member-benefits.md 切出的 3 个块。

    Returns:
        [id, ...]:每个块在表 knowledge_chunks 里的 id,顺序与 chunks 一致。
        id 由 MySQL 自增生成分配,数字随表里已有的行数变化。
    """
    # 用来收集每个块插入后得到的 id
    # 例:ids = [1, 2, 3]
    ids: list[int] = []
    # 按列表顺序逐个取出知识块
    # 例:c = Chunk(category='会员权益', questions='会员等级', section_path='会员权益 / 会员等级',
    #               content_type='policy', is_key_clause=0,
    #               answer='会员分普通、银卡、金卡三档,按累计消费自动升级,升级后立即生效,等级有效期为自然年。\n累计消费 1000 元起升银卡,累计消费 5000 元起升金卡。\n银卡享商品 9 折,金卡享商品 95 折并额外获赠一张店铺券。\n金卡会员每月享 3 次免运费,银卡会员每月 1 次。\n金卡会员生日当月可领取猫罐头礼盒一份,需在会员中心手动领取,过期不补发。')
    for c in chunks:
        # 把这一个块插入 MySQL 表 knowledge_chunks,返回这一行的 id
        # 例:cid = 1
        # vectorize_status 这一列这里没有传,由表定义的默认值设为 'pending'
        # prev_chunk_id、next_chunk_id 两列这一步也先不填,留到下面的循环
        cid = await repository.insert_knowledge_chunk(
            c.category, c.questions, c.answer,
            section_path=c.section_path, content_type=c.content_type,
            is_key_clause=c.is_key_clause,
        )
        # 把这个块的 id 记进 ids
        ids.append(cid)
    # 再按顺序遍历 ids:i 是位置(从 0 开始),cid 是这个位置上的 id
    # 例:第 2 次 i = 1,cid = 2
    for i, cid in enumerate(ids):
        # prev_id = 前一个块的 id;第一个块没有前一个,写 None
        # 例:i = 1 时 prev_id = 1;i = 0 时 prev_id = None
        # i > 0 不能省:i = 0 时 ids[i - 1] 等于 ids[-1],会取到最后一个块
        prev_id = ids[i - 1] if i > 0 else None
        # next_id = 后一个块的 id;最后一个块没有后一个,写 None
        # 例:i = 1 时 next_id = 3;i = 2 时 next_id = None
        next_id = ids[i + 1] if i < len(ids) - 1 else None
        # 把 prev_id、next_id 写进 MySQL 表 knowledge_chunks 里 id = cid 这一行的两列
        # 例:3 个块依次写入 (prev_chunk_id, next_chunk_id) = (None, 2)、(1, 3)、(2, None)
        await repository.set_chunk_neighbors(cid, prev_id, next_id)
    # 返回全部 id,顺序与传入的 chunks 一致
    # 例:ids = [1, 2, 3]
    return ids


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


async def vectorize_pending(client=None, batch_size: int = 64, collection: str = milvus_client.COLLECTION) -> int:
    """幂等可重跑:取 pending → 拼 category+questions+answer → 嵌入 + BM25 text → Milvus upsert(PK=id)
    → 回填 vector_id、status=done。
    ch09:client 缺省时在 Milvus 专用线程内惰性创建,upsert/flush 也走 acall——
    server 进程(审核通过写回)与脚本两个场景共用一条安全路径(gRPC 客户端跨线程
    共享在 async server 下会间歇空返回,见 retrieval.py 注)。

    Args:
        client: Milvus 客户端;None 表示在 Milvus 专用线程内现取单例(server 进程场景)。
        batch_size: 每批一起嵌入的块数。
        collection: 目标集合名;测试传临时集合名。

    Returns:
        本轮处理的块数。例:清库后首跑(52 条 pending)返回 52;
        嵌入中途崩过一次再重跑,只捡剩余 pending,返回剩余那条数。
    """
    # 捞出 MySQL 表 knowledge_chunks 里全部 status='pending' 的行(幂等的根基:已 done 的不碰)
    pending = await repository.list_pending_chunks()
    # 本轮已处理完的块数计数器
    done = 0
    # 逐批处理:batch = 切出来的一小段 pending(list[KnowledgeChunk],最多 batch_size 条)
    # 例:52 条 pending、batch_size=64 → 只有 1 批;120 条 → 2 批(64 + 56)
    for batch in _batches(pending, batch_size):
        # 把每块的 category、questions、answer 用换行拼成一段文字,给嵌入模型和 BM25 用
        # 拼 3 个字段而不是只嵌 answer:标题命中往往比正文命中更准,BM25 也靠这些字段供词
        # 例:t = '会员权益\n积分怎么攒\n实付金额每 1 元累计 1 积分,运费与优惠券抵扣部分不计积分。\n…'
        texts = [f"{r.category}\n{r.questions}\n{r.answer}" for r in batch]
        # 批量嵌入:发硅基流动的 BGE-M3,每段文字回来 1024 个浮点数
        # 例:16 条一批 → 16 个向量,和 texts 一一对应
        vectors = await embeddings.embed_texts(texts)
        # 组装 Milvus 的行:sparse 这一列不在这里——Milvus 的 BM25 Function 根据 text 自动生成
        # id 直接用 MySQL 的主键 = 两库对齐的锚点;or "" 防 MySQL 里的 NULL 进不了 Milvus 的 VARCHAR
        rows = [
            {"id": r.id, "dense": v, "text": t,
             "question": r.questions, "answer": r.answer,
             "section_path": r.section_path or "", "content_type": r.content_type or "",
             "category": r.category or ""}
            for r, v, t in zip(batch, vectors, texts)
        ]

        # 定义一个"在本批数据上做 Milvus 写入"的闭包;rows=rows 是默认参数快照,
        # 防闭包延迟绑定导致循环里后面的批次覆盖前面的 rows
        def work_upsert(rows=rows):
            c = client or milvus_client.get_client()
            # 确保集合存在(没有就建);写之前再保一次,让本函数不依赖调用方先建表
            milvus_client.ensure_collection(c, collection=collection)
            # 按主键 upsert 写入 Milvus 的内存缓冲区(Growing Segment):id 已存在就覆盖,不存在就插入(重跑不会产生重复行)
            # 注意:此时数据还在缓冲区,尚未封存落盘和建好索引
            milvus_client.upsert_vectors(c, rows, collection=collection)
        # Milvus 的同步调用必须经 acall 挪到专用单线程执行(见文件头 ch09 注)
        await milvus_client.acall(work_upsert)
        # 本批逐块回填 MySQL:status 改 done,vector_id 存 Milvus 主键(和 id 相同值的字符串)
        # 每批写完立刻回填 —— 崩溃重跑只捡还没回填的批(批级提交就是恢复的最小单位)
        for r in batch:
            await repository.mark_chunk_vectorized(r.id, str(r.id))
        # 累加本批块数
        done += len(batch)
    # 只要本轮有新写入,全部批次结束后统一 flush 刷盘一次(避免每批都刷产生碎片和耗时)
    if done:
        def work_flush():
            c = client or milvus_client.get_client()
            # 强制 Milvus 把缓冲区(Growing Segment)里的新数据封存落盘、建好 dense/sparse(BM25)索引并更新总行数
            # 不 flush 的话,新数据对 BM25 检索不可见,且立即对账时集合总行数可能偏少
            milvus_client.flush(c, collection=collection)
        await milvus_client.acall(work_flush)
    # 返回本轮处理的块数;调用方(scripts/vectorize_kb.py)拿它和 Milvus 总行数对账
    return done
