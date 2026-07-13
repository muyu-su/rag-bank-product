"""
=============================================================================
银行产品智能问答 RAG 系统 — 测试包

运行方式：
    # 运行所有测试
    pytest tests/ -v

    # 运行特定类别
    pytest tests/test_splitter.py -v
    pytest tests/test_integration.py -v

    # 跳过需要向量库数据的测试
    pytest tests/ -v -k "not integration"

    # 生成覆盖率报告
    pytest tests/ -v --cov=src --cov-report=html
"""
