"""
银行产品智能问答 RAG 系统 — 核心模块包

使用方式:
    from src.pipeline import ingest_pipeline, query_pipeline
    from src.config import config

    # 入库
    result = ingest_pipeline(documents_dir="./data/documents")
    print(f"入库 {result['chunks']} 个片段")

    # 问答
    answer = query_pipeline("三年期大额存单利率是多少？")
    print(answer["answer"])
"""
