"""
=============================================================================
银行产品智能问答 RAG 系统 — 测试共享 Fixtures
=============================================================================

提供所有测试文件共用的：
- 临时文件准备（有效/无效/空文件）
- Embedding 模型缓存
- Chroma 向量库实例（隔离的测试 collection）
"""

import json
import os
import sys
import tempfile
import pytest
from pathlib import Path

# 确保 src 可导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.documents import Document

from src.config import config

# ── 测试数据目录（避免污染真实数据） ─────────────────────────────────────────
TEST_DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "data", "documents"
)
# 确保测试数据目录存在
os.makedirs(TEST_DATA_DIR, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# 文档 Fixtures
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def sample_documents() -> list:
    """
    构造一组模拟的银行产品 Document 对象，用于分块测试。

    包含：存款、贷款、理财、信用卡 4 种类型，
    每个 Document 含 page_content 和 metadata（source, page）。
    """
    return [
        Document(
            page_content="三年期大额存单的年利率为2.00%，起存金额为20万元人民币。"
                         "提前支取将按照活期利率计算利息。大额存单支持行内转让。",
            metadata={"source": "大额存单说明书.pdf", "page": 0, "doc_type": "pdf"},
        ),
        Document(
            page_content="个人住房贷款最长贷款期限为30年，申请人年龄需在18至65周岁之间。"
                         "首套房公积金贷款利率为2.6%，商业贷款利率以LPR为基准浮动。",
            metadata={"source": "个人住房贷款产品介绍.md", "page": 0, "doc_type": "md"},
        ),
        Document(
            page_content="工商银行白金信用卡年费为2000元每年。年消费满20万元可免除当年年费。"
                         "金卡年费为100元，消费5笔或累计满5000元可免年费。境外消费免外汇兑换手续费。",
            metadata={"source": "信用卡产品介绍.docx", "page": 0, "doc_type": "docx"},
        ),
        Document(
            page_content="小微企业科创贷最高额度为1000万元，利率在3.10%至3.3%之间。"
                         "申请条件：企业成立满2年、纳税评级A/B/M级、信用状况良好。",
            metadata={"source": "小微企业贷款产品介绍.txt", "page": 0, "doc_type": "txt"},
        ),
        Document(
            page_content="华夏理财固定收益纯债型封闭式8号产品风险评级为PR2中低风险，"
                         "业绩比较基准为4.10%。产品投资于固定收益类金融工具，"
                         "适合稳健型及以上客户。理财非存款，投资须谨慎。",
            metadata={"source": "理财产品说明书.pdf", "page": 0, "doc_type": "pdf"},
        ),
    ]


@pytest.fixture
def long_text_document() -> Document:
    """
    构造一份较长的文档，用于测试分块和 overlap 验证。

    包含中英文混合、数字、特殊字符。
    """
    text = (
        "第一章 产品概述\n\n"
        "本产品为三年期大额存单，年利率为2.00%，起存金额20万元。\n"
        "第二章 计息规则\n\n"
        "计息方式为固定利率，付息方式为到期一次性还本付息。\n"
        "提前支取按支取日挂牌活期利率计息，活期利率为0.2%。\n"
        "第三章 转让规则\n\n"
        "本产品支持行内转让，公开转让和指定购买人转让两种方式。\n"
        "转让后原持有人不再享有产品权益，受让人承接全部权利和义务。\n"
        "第四章 风险提示\n\n"
        "本产品纳入存款保险基金保障范围，受《存款保险条例》保护。\n"
        "最高偿付限额为人民币50万元。信息传递风险和不可抗力风险由客户承担。\n"
        "第五章 附则\n\n"
        "本说明书解释权归银行所有。如有争议，协商解决。\n"
    )
    return Document(
        page_content=text,
        metadata={"source": "完整产品说明书.pdf", "page": 0, "doc_type": "pdf"},
    )


@pytest.fixture
def empty_documents() -> list:
    """空文档列表，用于测试空输入处理。"""
    return []


# ═════════════════════════════════════════════════════════════════════════════
# Ground Truth Fixtures
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def sample_qa_pairs() -> list:
    """
    5 条标准 QA 对，用于集成测试和检索验证。
    提取自 ground_truth.json 前 5 条。
    """
    return [
        {
            "id": "GT-001",
            "question": "三年期大额存单的年利率是多少？",
            "ground_truth": "三年期大额存单年利率为2.00%。",
        },
        {
            "id": "GT-002",
            "question": "大额存单的起存金额是多少？",
            "ground_truth": "个人大额存单的认购起点为20万元人民币。",
        },
        {
            "id": "GT-003",
            "question": "个人住房贷款最长可以贷多少年？",
            "ground_truth": "个人住房贷款最长贷款期限为30年。",
        },
        {
            "id": "GT-004",
            "question": "工商银行白金信用卡的年费是多少？",
            "ground_truth": "白金信用卡年费为2000元每年。",
        },
        {
            "id": "GT-020",
            "question": "等额本息和等额本金还款方式有什么不同？",
            "ground_truth": "等额本息每月还款固定，等额本金每月本金固定、利息递减。",
        },
    ]


# ═════════════════════════════════════════════════════════════════════════════
# 临时文件 Fixtures
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def temp_empty_file():
    """创建临时空文件（0 字节），用于测试空文件处理（UT-LOAD-006）。"""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        pass  # 空文件
    yield f.name
    os.unlink(f.name)


@pytest.fixture
def temp_unsupported_file():
    """创建不支持格式的临时文件（.png），用于测试格式校验（UT-LOAD-005）。"""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        f.write(b"fake image data")
    yield f.name
    os.unlink(f.name)


@pytest.fixture
def temp_invalid_path():
    """返回一个不存在的文件路径。"""
    return "/tmp/nonexistent_file_for_test.pdf"
