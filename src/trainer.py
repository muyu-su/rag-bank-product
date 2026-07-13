"""
=============================================================================
银行产品智能问答 RAG 系统 — PyTorch 模型管理与 LoRA 微调（v3.0 新增）
=============================================================================

核心功能：
1. PyTorch 设备管理（CUDA/MPS/CPU 自动检测 + 显存优化）
2. LoRA 适配器创建（基于 peft 库的 LoRA 配置工厂）
3. 微调数据集构建（从银行产品文档生成正负例训练对）
4. 训练循环封装（Trainer + 回调 + 检查点保存）
5. LoRA 模型加载与推理（微调后模型的热替换）

技术选型：
- peft:           LoRA 适配器注入（轻量微调，仅训练 ~0.1% 参数）
- transformers:   模型加载与训练
- accelerate:     多 GPU 训练加速
- bitsandbytes:   4bit/8bit 量化（可选，降低显存需求）

LoRA 微调目标：
- Embedding 模型 (BGE)：用银行产品领域的正负例对微调，增强银行术语语义理解
- Reranker 模型:     用问答对微调，提升重排序精度

使用方式:
    # 1. 准备训练数据
    python -m train.prepare_data --domain banking

    # 2. 微调 Embedding 模型
    python -m train.train_embedding_lora

    # 3. 加载微调后模型
    from src.trainer import load_lora_model
    model = load_lora_model(base_model="BAAI/bge-large-zh-v1.5",
                            lora_path="train/output/bge-banking-lora")

参考文档：PRD §八 排期范围 — "后续版本：LoRA 微调"
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader

from .config import config

logger = logging.getLogger("rag_bank_product.trainer")


# ═════════════════════════════════════════════════════════════════════════════
# 一、PyTorch 设备管理
# ═════════════════════════════════════════════════════════════════════════════

def get_device(verbose: bool = True) -> torch.device:
    """
    自动检测最优可用设备: CUDA > MPS (Apple Silicon) > CPU。

    同时配置 CUDA 显存限制（config.gpu_memory_fraction）。

    Returns:
        torch.device
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        # 设置显存使用上限
        if config.gpu_memory_fraction < 1.0:
            torch.cuda.set_per_process_memory_fraction(config.gpu_memory_fraction)
        if verbose:
            gpu_name = torch.cuda.get_device_name(0)
            mem_total = torch.cuda.get_device_properties(0).total_mem / 1024**3
            logger.info("使用 GPU: %s (%.1f GB, 显存限制 %.0f%%)",
                        gpu_name, mem_total, config.gpu_memory_fraction * 100)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        if verbose:
            logger.info("使用 Apple Metal (MPS)")
    else:
        device = torch.device("cpu")
        if verbose:
            logger.info("使用 CPU")

    return device


def get_torch_dtype() -> torch.dtype:
    """
    根据配置返回推荐的 PyTorch 数据类型。

    config.torch_dtype:
    - "fp16" → float16（显存减半，适合大多数 GPU）
    - "bf16" → bfloat16（需要 Ampere 架构+）
    - "no"/"fp32" → float32
    """
    mapping = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
        "no": torch.float32,
    }
    return mapping.get(config.torch_dtype, torch.float16)


def clear_gpu_cache():
    """清理 GPU 缓存（在训练轮次间调用可减少显存碎片）。"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ═════════════════════════════════════════════════════════════════════════════
# 二、LoRA 微调配置工厂
# ═════════════════════════════════════════════════════════════════════════════

def create_lora_config(
    r: Optional[int] = None,
    alpha: Optional[int] = None,
    dropout: Optional[float] = None,
    target_modules: Optional[List[str]] = None,
) -> "LoraConfig":
    """
    创建 LoRA 微调配置。

    基于 peft 库的 LoraConfig，参数使用 config 默认值。

    LoRA 原理：
    - 冻结预训练模型的全部权重
    - 在 attention 层的 query/key/value 矩阵旁插入低秩分解矩阵 A·B
    - 仅训练 A 和 B（参数量通常仅为原始模型的 0.01%-0.5%）
    - 推理时将 A·B 合并回原始权重（merge），无额外延迟

    Args:
        r:             LoRA rank（低秩维度），默认 config.lora_r = 8
        alpha:         缩放因子，默认 config.lora_alpha = 16
        dropout:       Dropout 率，默认 config.lora_dropout = 0.1
        target_modules: 要注入 LoRA 的模块名列表

    Returns:
        peft.LoraConfig 实例

    参考：Hu et al. "LoRA: Low-Rank Adaptation of Large Language Models" (2021)
    """
    try:
        from peft import LoraConfig, TaskType
    except ImportError:
        raise ImportError(
            "请先安装 peft 库: pip install peft --break-system-packages"
        )

    return LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,  # Embedding 任务
        r=r or config.lora_r,
        lora_alpha=alpha or config.lora_alpha,
        lora_dropout=dropout or config.lora_dropout,
        target_modules=list(target_modules or config.lora_target_modules),
        bias="none",
    )


# ═════════════════════════════════════════════════════════════════════════════
# 三、LoRA 模型加载与推理
# ═════════════════════════════════════════════════════════════════════════════

def load_lora_model(
    base_model_name: str,
    lora_path: str,
    device: Optional[torch.device] = None,
) -> "PeftModel":
    """
    加载 LoRA 微调后的模型（Base + LoRA 适配器合并）。

    Args:
        base_model_name: HuggingFace 基础模型名（如 "BAAI/bge-large-zh-v1.5"）
        lora_path:       LoRA 适配器保存路径
        device:          目标设备，默认自动检测

    Returns:
        peft.PeftModel 实例（含合并后的 LoRA 权重）

    Usage:
        model = load_lora_model(
            base_model_name="BAAI/bge-large-zh-v1.5",
            lora_path="train/output/bge-banking-lora/checkpoint-best",
        )
        embedding = model.encode("三年期大额存单利率")
    """
    try:
        from peft import PeftModel
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        raise ImportError("请安装 peft + transformers: pip install peft transformers --break-system-packages")

    target_device = device or get_device()

    logger.info("加载 LoRA 模型: base=%s, lora=%s", base_model_name, lora_path)

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)

    # 加载基础模型（使用混合精度）
    dtype = get_torch_dtype()
    base_model = AutoModel.from_pretrained(
        base_model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map="auto" if str(target_device) == "cuda" else None,
    )
    if str(target_device) != "cuda":
        base_model = base_model.to(target_device)

    # 加载 LoRA 适配器并合并
    model = PeftModel.from_pretrained(base_model, lora_path)
    model = model.merge_and_unload()  # 合并 LoRA 权重到基础模型

    model.eval()
    logger.info("LoRA 模型加载完成（已合并权重）")

    return model, tokenizer


# ═════════════════════════════════════════════════════════════════════════════
# 四、微调数据集构建
# ═════════════════════════════════════════════════════════════════════════════

class BankingPairDataset(Dataset):
    """
    银行产品领域微调数据集。

    每条样本为一对文本 + 相似度标签：
    - (query, positive_doc, 1.0) → 正例：query 和文档语义相关
    - (query, negative_doc, 0.0) → 负例：query 和文档不相关

    用于微调 Embedding 模型的对比学习能力。
    """

    def __init__(
        self,
        data: List[Dict],
        tokenizer,
        max_length: Optional[int] = None,
    ):
        """
        Args:
            data:       [{"query": str, "document": str, "label": float}, ...]
            tokenizer:  HuggingFace tokenizer
            max_length: 最大编码长度
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length or config.lora_max_length

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx]
        query_enc = self.tokenizer(
            item["query"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        doc_enc = self.tokenizer(
            item["document"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "query_input_ids": query_enc["input_ids"].squeeze(0),
            "query_attention_mask": query_enc["attention_mask"].squeeze(0),
            "doc_input_ids": doc_enc["input_ids"].squeeze(0),
            "doc_attention_mask": doc_enc["attention_mask"].squeeze(0),
            "label": torch.tensor(item["label"], dtype=torch.float),
        }


class ContrastiveLoss(torch.nn.Module):
    """
    对比学习损失函数。

    基于余弦相似度的 Margin Ranking Loss：
    - 正例对（label=1）：query-doc 余弦相似度应该高
    - 负例对（label=0）：query-doc 余弦相似度应该低

    Loss = max(0, margin - cos_sim_pos + cos_sim_neg)
    """

    def __init__(self, margin: float = 0.5):
        super().__init__()
        self.margin = margin
        self.cos = torch.nn.CosineSimilarity(dim=1)

    def forward(
        self,
        query_emb: torch.Tensor,
        doc_emb: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            query_emb: (batch_size, hidden_dim)
            doc_emb:   (batch_size, hidden_dim)
            labels:    (batch_size,) — 1.0 表示正例, 0.0 表示负例

        Returns:
            scalar loss
        """
        sim = self.cos(query_emb, doc_emb)  # (batch_size,)
        # 正例损失: 1 - similarity（相似度越高损失越小）
        # 负例损失: max(0, similarity)（相似度越低损失越小）
        pos_loss = labels * (1.0 - sim)
        neg_loss = (1.0 - labels) * torch.clamp(sim - self.margin, min=0.0)
        return (pos_loss + neg_loss).mean()


# ═════════════════════════════════════════════════════════════════════════════
# 五、训练循环封装
# ═════════════════════════════════════════════════════════════════════════════

def train_lora_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    epoch: int,
    log_interval: int = 10,
) -> float:
    """
    单轮 LoRA 训练循环。

    Args:
        model:       PeftModel 实例
        dataloader:  训练数据迭代器
        optimizer:   优化器
        loss_fn:     损失函数
        device:      训练设备
        epoch:       当前轮次
        log_interval: 每 N 步打印一次 loss

    Returns:
        本轮平均 loss
    """
    model.train()
    total_loss = 0.0

    for step, batch in enumerate(dataloader):
        # 移动到 GPU
        q_ids = batch["query_input_ids"].to(device)
        q_mask = batch["query_attention_mask"].to(device)
        d_ids = batch["doc_input_ids"].to(device)
        d_mask = batch["doc_attention_mask"].to(device)
        labels = batch["label"].to(device)

        # 前向传播
        optimizer.zero_grad()

        # 获取 query embedding（取最后一层 [CLS] token）
        q_out = model(input_ids=q_ids, attention_mask=q_mask)
        q_emb = q_out.last_hidden_state[:, 0, :]  # (batch, hidden_dim)

        # 获取 document embedding
        d_out = model(input_ids=d_ids, attention_mask=d_mask)
        d_emb = d_out.last_hidden_state[:, 0, :]

        # 计算 loss
        loss = loss_fn(q_emb, d_emb, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (step + 1) % log_interval == 0:
            logger.info(
                "Epoch %d | Step %d/%d | Loss: %.4f",
                epoch, step + 1, len(dataloader), loss.item(),
            )

    avg_loss = total_loss / max(len(dataloader), 1)
    logger.info("Epoch %d 完成 | Average Loss: %.4f", epoch, avg_loss)
    return avg_loss


def save_lora_checkpoint(
    model: torch.nn.Module,
    output_dir: str,
    epoch: int,
    loss: float,
    is_best: bool = False,
) -> str:
    """
    保存 LoRA 模型检查点。

    Args:
        model:      PeftModel 实例
        output_dir: 输出根目录
        epoch:      当前轮次
        loss:       当前 loss
        is_best:    是否为最佳检查点

    Returns:
        保存路径
    """
    checkpoint_dir = os.path.join(
        output_dir,
        "checkpoint-best" if is_best else f"checkpoint-epoch-{epoch}",
    )
    os.makedirs(checkpoint_dir, exist_ok=True)

    # peft 模型保存 LoRA 适配器权重（仅 ~几 MB）
    model.save_pretrained(checkpoint_dir)

    # 保存训练状态
    import json
    with open(os.path.join(checkpoint_dir, "train_state.json"), "w") as f:
        json.dump({"epoch": epoch, "loss": loss}, f)

    logger.info("检查点已保存: %s (loss=%.4f)", checkpoint_dir, loss)
    return checkpoint_dir
