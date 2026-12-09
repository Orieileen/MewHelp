import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor

from pymilvus import (
    AnnSearchRequest, DataType, Function, FunctionType, MilvusClient, RRFRanker,
)

from app.config import settings

COLLECTION = "knowledge"
DIM = 1024

# 专用单线程执行器:同步 pymilvus(gRPC)客户端在多线程间共享会间歇静默返回空
# (async server 用 uvloop + 默认多线程 to_thread 时实测复现)。把所有 Milvus 调用
# 固定到这一个线程(客户端亦在此线程惰性创建),即单线程独占,间歇空返回根治。
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="milvus")


async def acall(fn, *args, **kwargs):
    """在专用单线程上执行同步 pymilvus 调用(供 async 在线路径用)。"""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_EXECUTOR, functools.partial(fn, *args, **kwargs))

_CLIENT: MilvusClient | None = None
_ensured: set[str] = set()

_OUTPUT = ["question", "answer", "section_path", "content_type", "category"]


def get_client(uri: str | None = None) -> MilvusClient:
    """默认返回进程内单例(连 Standalone);传 uri(测试)返回独立客户端。"""
    global _CLIENT
    if uri is not None:
        return MilvusClient(uri=uri)
    if _CLIENT is None:
        _CLIENT = MilvusClient(uri=settings.milvus_uri)
    return _CLIENT


def ensure_collection(client: MilvusClient, collection: str = COLLECTION) -> None:
    """保证 Milvus 里有这个集合并已加载进内存,没有就按 knowledge 的表结构新建。

    Args:
        client: 连 Milvus 的客户端。
        collection: 集合名,默认是 "knowledge";测试时传临时集合名。
    """
    # 这个进程已经为单例客户端处理过这个集合名,直接返回,不再连接 Milvus
    # 例:在线检索每次请求都会调用本函数,第二次起都从这里返回
    if client is _CLIENT and collection in _ensured:
        return
    # 问 Milvus 有没有这个集合
    if client.has_collection(collection):
        # 集合已存在:把它加载进内存,加载后才能检索
        client.load_collection(collection)
    else:
        # 集合不存在:开始定义表结构
        schema = client.create_schema(auto_id=False)
        # 主键,存 MySQL 表 knowledge_chunks 的 id,所以 auto_id=False 由写入方自己给值
        schema.add_field("id", DataType.INT64, is_primary=True)
        # 稠密向量字段,存 bge-m3 算出的 1024 个浮点数,按语义检索时用
        schema.add_field("dense", DataType.FLOAT_VECTOR, dim=DIM)
        # text = category + questions + answer 拼成的一段文字,按关键词检索(BM25)时用
        # 例:'手册\n保修说明\n电子类商品保修 12 个月,自签收日起算;人为损坏不在保修范围。'
        # enable_analyzer + chinese:让 Milvus 按中文规则把 text 切成词
        # max_length=16384:当前 52 个块里 text 最长 293 个字符,留余量给以后更长的块
        schema.add_field("text", DataType.VARCHAR, max_length=16384,
                         enable_analyzer=True, analyzer_params={"type": "chinese"})
        # 稀疏向量字段,写入方不填,由下面的 text_bm25 函数根据 text 自动生成
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        # question = 小节标题,例:'保修说明'
        schema.add_field("question", DataType.VARCHAR, max_length=2048)
        # answer = 块正文
        schema.add_field("answer", DataType.VARCHAR, max_length=8192)
        # section_path = 完整标题路径,例:'售后手册 / 保修说明'
        schema.add_field("section_path", DataType.VARCHAR, max_length=512)
        # content_type = 内容类型,例:'manual'
        schema.add_field("content_type", DataType.VARCHAR, max_length=32)
        # category = 上级标题路径,例:'手册'
        schema.add_field("category", DataType.VARCHAR, max_length=255)
        # 给表加一个自动计算规则
        schema.add_function(Function(
            # 规则的名字
            name="text_bm25",
            # 输入:读 text 字段
            input_field_names=["text"],
            # 输出:把算出的 BM25 稀疏向量写进 sparse 字段
            output_field_names=["sparse"],
            # 规则类型:BM25
            function_type=FunctionType.BM25,
        ))
        # 开始定义索引
        index_params = client.prepare_index_params()
        # dense 字段的索引:Milvus 自动选索引算法,相似度用余弦
        index_params.add_index(field_name="dense", index_type="AUTOINDEX", metric_type="COSINE")
        # sparse 字段的索引:稀疏倒排索引,打分用 BM25
        index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        # 按上面的表结构和索引建表
        client.create_collection(collection, schema=schema, index_params=index_params)
        # 把新建的表加载进内存
        client.load_collection(collection)
    # 只有单例客户端才记进 _ensured;测试用的独立客户端不记,每次都会重新检查
    if client is _CLIENT:
        # 例:_ensured = {'knowledge'}
        _ensured.add(collection)


def upsert_vectors(client: MilvusClient, rows: list[dict], collection: str = COLLECTION) -> None:
    if rows:
        client.upsert(collection, rows)


def flush(client: MilvusClient, collection: str = COLLECTION) -> None:
    """刷盘:新 upsert 的数据须 flush 后才可被 BM25/检索命中(Task 1 实证)。"""
    client.flush(collection)


def _cat_expr(category: str | None) -> str:
    return f'category == "{category}"' if category else ""


def _hit(h: dict) -> dict:
    e = h["entity"]
    return {"id": h["id"], "score": float(h["distance"]),
            "question": e["question"], "answer": e["answer"],
            "section_path": e["section_path"], "content_type": e["content_type"],
            "category": e["category"]}


def dense_search(client, vector, top_k, category=None, collection=COLLECTION) -> list[dict]:
    res = client.search(collection, data=[vector], anns_field="dense", limit=top_k,
                        output_fields=_OUTPUT, search_params={"metric_type": "COSINE"},
                        filter=_cat_expr(category))
    # Standalone COSINE 的 distance 即相似度(越大越相似),与 Lite 的「1-相似度」不同
    return [_hit(h) for h in res[0]]


def bm25_search(client, text, top_k, category=None, collection=COLLECTION) -> list[dict]:
    res = client.search(collection, data=[text], anns_field="sparse", limit=top_k,
                        output_fields=_OUTPUT, search_params={"metric_type": "BM25"},
                        filter=_cat_expr(category))
    return [_hit(h) for h in res[0]]


def hybrid_search(client, vector, text, top_k, recall=50, category=None, collection=COLLECTION) -> list[dict]:
    expr = _cat_expr(category)
    dense_req = AnnSearchRequest(data=[vector], anns_field="dense",
                                 param={"metric_type": "COSINE"}, limit=recall, expr=expr)
    sparse_req = AnnSearchRequest(data=[text], anns_field="sparse",
                                  param={"metric_type": "BM25"}, limit=recall, expr=expr)
    res = client.hybrid_search(collection, reqs=[dense_req, sparse_req], ranker=RRFRanker(),
                               limit=top_k, output_fields=_OUTPUT)
    return [_hit(h) for h in res[0]]


def count(client, collection: str = COLLECTION) -> int:
    return client.query(collection, filter="id >= 0", output_fields=["count(*)"])[0]["count(*)"]


def drop(client, collection: str) -> None:
    if client.has_collection(collection):
        client.drop_collection(collection)
