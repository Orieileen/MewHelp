from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import settings


class Base(DeclarativeBase):
    pass


# 全局数据库引擎:内部养着一个 MySQL 连接池(启动时建,常驻进程全程复用)
# database_url 读自 .env 的 DATABASE_URL(例:mysql+asyncmy://root:root@localhost:3306/mewhelp)
# pool_pre_ping=True:每次从池里拿连接先 ping 一下,连接已被服务端掐断就自动重建
engine = create_async_engine(settings.database_url, pool_pre_ping=True)

# 全局会话工厂:每次数据库操作调 async_session() 领一个崭新的 AsyncSession,
# 标准用法是 repository 里的 async with db.async_session() as s: 用完自动归还池子
# expire_on_commit=False:commit 之后对象的属性留在内存不作废——
# insert_knowledge_chunk 里 commit 完马上 return row.id,靠的就是这个配置不用再查一次库
async_session: async_sessionmaker[AsyncSession] = async_sessionmaker(
    engine, expire_on_commit=False
)
