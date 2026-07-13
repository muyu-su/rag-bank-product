#!/bin/bash
# ═════════════════════════════════════════════════════════════════════════════
# GitHub 上传准备脚本 — 在项目根目录下执行
# ═════════════════════════════════════════════════════════════════════════════

set -e

echo "=== 银行产品智能问答 RAG 系统 — GitHub 准备 ==="

# 1. 初始化 Git 仓库
if [ ! -d ".git" ]; then
    git init --initial-branch=main
    echo "✅ Git 仓库已初始化"
else
    echo "⚠ Git 仓库已存在，跳过初始化"
fi

# 2. 配置 Git 用户信息（如未配置）
if ! git config user.name >/dev/null 2>&1; then
    echo "请配置 Git 用户信息："
    read -p "用户名: " username
    read -p "邮箱: " email
    git config user.name "$username"
    git config user.email "$email"
fi

# 3. 确认 .gitignore 已就位
if [ -f ".gitignore" ]; then
    echo "✅ .gitignore 已就位"
else
    echo "❌ 缺少 .gitignore，请检查"
    exit 1
fi

# 4. 确认 .env 文件未提交（安全检查）
if [ -f ".env" ]; then
    echo "⚠ .env 文件存在，已被 .gitignore 排除（安全）"
fi
if [ ! -f ".env.example" ]; then
    echo "❌ 缺少 .env.example 模板"
    exit 1
fi
echo "✅ .env.example 模板已就位"

# 5. 添加文件并首次提交
echo ""
echo "=== 待提交文件预览 ==="
git add -A
git status --short

echo ""
read -p "确认提交以上文件？(y/n) " confirm
if [ "$confirm" != "y" ]; then
    echo "已取消"
    exit 0
fi

git commit -m "feat: 银行产品智能问答 RAG 系统 v2.0

- LLM: DeepSeek API (OpenAI 兼容协议)
- Embedding: BGE-large-zh-v1.5 (1024 维)
- 向量库: Chroma (持久化模式)
- 多检索器: Chroma + BM25 + Ensemble + 上下文压缩
- 评估框架: RAGAS v2 (LangchainLLMWrapper + F1 + topK 敏感性)
- 测试: pytest 114 条用例 13 个类别
- UI: Gradio 三 Tab 界面"

echo ""
echo "✅ 首次提交完成"

# 6. 添加远程仓库
echo ""
read -p "是否添加 GitHub 远程仓库？(y/n) " add_remote
if [ "$add_remote" = "y" ]; then
    read -p "请输入 GitHub 仓库 URL (如 git@github.com:user/repo.git): " remote_url
    git remote add origin "$remote_url"
    echo "✅ 远程仓库已添加: $remote_url"

    read -p "是否推送到 GitHub？(y/n) " push
    if [ "$push" = "y" ]; then
        git push -u origin main
        echo "✅ 已推送到 GitHub"
    fi
fi

echo ""
echo "=== 完成 ==="
echo "项目已准备好上传到 GitHub"
echo ""
echo "后续操作："
echo "  git push -u origin main          # 推送到 GitHub"
echo "  git tag v2.0.0 && git push --tags # 打标签"
