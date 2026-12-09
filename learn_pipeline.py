# 学习用透视脚本:盯着一篇 md 从原文走到入库前的 Chunk,每站停下打印。
# 任意删改,看完可删。运行:PYTHONPATH=. uv run python learn_pipeline.py [文件名]
import sys
from pathlib import Path

from app.kb import chunking, documents

file = Path(sys.argv[1] if len(sys.argv) > 1 else "data/kb/member-benefits.md")
md = file.read_text(encoding="utf-8")
STOP = "\n" + "=" * 60 + "\n"

print(STOP + f"【第 0 站】原文 {file.name}({len(md)} 字),前 5 行:")
print("\n".join(md.splitlines()[:5]))

sections = chunking.split_sections(md)
print(STOP + f"【第 1 站】split_sections 按标题切成 {len(sections)} 个 section:")
for i, s in enumerate(sections, 1):
    print(f"  {i}. 标题路径={s.metadata} 正文{len(s.page_content.strip())}字")

sec = sections[1] if len(sections) > 1 else sections[0]
body = sec.page_content.strip()
print(STOP + f"【第 2 站】盯住 section「{sec.metadata}」往下走")
print(f"  是表格吗? {chunking.is_table_block(body)}")

base = chunking.recursive_split(body, chunk_size=400, chunk_overlap=0)
print(f"  recursive_split(400字) → {len(base)} 块,各块字数 {[len(b) for b in base]}")
pieces = chunking.apply_sentence_overlap(base, overlap=60)
print(f"  apply_sentence_overlap(60字) → 各块字数 {[len(p) for p in pieces]}")
print(f"  块2 开头 30 字: {pieces[1][:30]!r}   ← 前一句的尾巴被带了过来" if len(pieces) > 1 else "")

chunks = documents.build_chunks(md, content_type="政策")
print(STOP + f"【第 3 站】build_chunks 总装 → {len(chunks)} 个 Chunk(这就是入库前最后形态):")
for c in chunks:
    print(f"  questions={c.questions!r} category={c.category!r} 关键条款={c.is_key_clause}")
    print(f"    answer({len(c.answer)}字): {c.answer[:40]!r}...")

print(STOP + "【第 4 站】再往下就是 dualwrite:这些 Chunk 批量 embed_texts 嵌入,\n"
      "双写进 MySQL(存原文)和 Milvus(存向量)。检索时用户提问 embed_query 后到 Milvus 找最近的块。\n"
      "想看入库代码,读 app/kb/dualwrite.py(只有 50 行)。")
