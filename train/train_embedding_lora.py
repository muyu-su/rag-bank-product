"""
=============================================================================
银行产品智能问答 RAG 系统 — LoRA Embedding 模型微调（v3.0 新增）
=============================================================================

对 BGE Embedding 模型进行银行产品领域的 LoRA 微调。

微调流程：
1. 加载预训练的 BGE 模型 + tokenizer
2. 注入 LoRA 适配器（仅训练 ~0.1% 参数）
3. 加载银行领域数据集
4. 对比学习训练循环（MultiNegativeRankingLoss）
5. 保存 LoRA 权重

使用方式：
    # 1. 先准备训练数据
    python -m train.prepare_data

    # 2. 执行微调
    python -m train.train_embedding_lora

    # 3. 使用微调后的模型
    from src.trainer import load_lora_model
    model, tokenizer = load_lora_model(
        base_model_name="BAAI/bge-large-zh-v1.5",
        lora_path="train/output/checkpoint-best",
    )
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer
from peft import get_peft_model

from src.config import config
from src.trainer import (
    get_device,
    get_torch_dtype,
    clear_gpu_cache,
    create_lora_config,
    BankingPairDataset,
    ContrastiveLoss,
    train_lora_epoch,
    save_lora_checkpoint,
)


def load_training_data(data_path: str = None):
    """从 JSONL 文件加载训练数据。"""
    data_path = data_path or os.path.join(config.train_data_path, "banking_pairs.jsonl")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"训练数据不存在: {data_path}\n请先运行 python -m train.prepare_data"
        )

    data = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))

    print(f"加载训练数据: {len(data)} 条")
    return data


def main():
    print("=" * 60)
    print("  LoRA Embedding 模型微调")
    print(f"  基础模型: {config.embedding_model_name}")
    print(f"  LoRA rank: {config.lora_r}")
    print(f"  Epochs: {config.lora_num_epochs}")
    print("=" * 60)

    # ── 1. 设备检查 ──
    device = get_device()
    dtype = get_torch_dtype()
    print(f"训练设备: {device}, dtype: {dtype}")

    # ── 2. 加载基础模型 ──
    print(f"\n加载基础模型: {config.embedding_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        config.embedding_model_name, trust_remote_code=True
    )

    base_model = AutoModel.from_pretrained(
        config.embedding_model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map="auto" if str(device) == "cuda" else None,
    )
    if str(device) != "cuda":
        base_model = base_model.to(device)

    # ── 3. 注入 LoRA ──
    lora_config = create_lora_config()
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    # ── 4. 加载数据集 ──
    data = load_training_data()
    dataset = BankingPairDataset(data, tokenizer)
    dataloader = DataLoader(
        dataset,
        batch_size=config.lora_batch_size,
        shuffle=True,
        num_workers=0,  # Windows 兼容性
    )
    print(f"数据集: {len(dataset)} 条, 每批 {config.lora_batch_size} 条")

    # ── 5. 训练配置 ──
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lora_learning_rate,
    )
    loss_fn = ContrastiveLoss(margin=0.3)

    # ── 6. 训练循环 ──
    best_loss = float("inf")
    os.makedirs(config.lora_output_dir, exist_ok=True)

    for epoch in range(1, config.lora_num_epochs + 1):
        print(f"\n--- Epoch {epoch}/{config.lora_num_epochs} ---")

        avg_loss = train_lora_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            epoch=epoch,
        )

        # 保存检查点
        is_best = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss

        save_lora_checkpoint(
            model=model,
            output_dir=config.lora_output_dir,
            epoch=epoch,
            loss=avg_loss,
            is_best=is_best,
        )

        clear_gpu_cache()

    print(f"\n✅ 训练完成！最佳 loss: {best_loss:.4f}")
    print(f"LoRA 模型保存在: {config.lora_output_dir}")


if __name__ == "__main__":
    main()
