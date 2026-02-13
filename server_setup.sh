#!/bin/bash
# ============================================================
# 陈奕迅声音克隆 — 服务器端一键部署脚本
# Eason Chan Voice Clone — Server Setup Script
#
# 使用方法:
#   1. git clone 你的仓库
#   2. 将 data_pack.tar.gz 上传到项目根目录
#   3. bash server_setup.sh
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "🎤 陈奕迅声音克隆 — 服务器端部署"
echo "============================================================"

# ---- Step 1: 检测 GPU ----
echo ""
echo ">>> Step 1: 检测 GPU..."
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    echo "✅ NVIDIA GPU 检测成功"
    DEVICE="CU128"
    CUDA_VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    echo "   Driver: $CUDA_VER"
else
    echo "⚠️  未检测到 NVIDIA GPU，将使用 CPU 训练（速度慢）"
    DEVICE="CPU"
fi

# ---- Step 2: Conda 环境 ----
echo ""
echo ">>> Step 2: 创建 Conda 环境..."
if conda info --envs | grep -q "eason-voice"; then
    echo "✅ eason-voice 环境已存在，跳过创建"
else
    conda create -n eason-voice python=3.10 -y
    echo "✅ eason-voice 环境创建成功"
fi

# ---- Step 3: 克隆 GPT-SoVITS ----
echo ""
echo ">>> Step 3: 克隆 GPT-SoVITS..."
if [ -d "GPT-SoVITS" ]; then
    echo "✅ GPT-SoVITS 目录已存在，跳过克隆"
else
    git clone https://github.com/RVC-Boss/GPT-SoVITS.git
    echo "✅ GPT-SoVITS 克隆成功"
fi

# ---- Step 4: 安装依赖 ----
echo ""
echo ">>> Step 4: 安装依赖..."
eval "$(conda shell.bash hook)"
conda activate eason-voice

cd GPT-SoVITS

# 检测 CUDA 版本
if [ "$DEVICE" != "CPU" ]; then
    if command -v nvcc &>/dev/null; then
        NVCC_VER=$(nvcc --version | grep release | sed 's/.*release //' | sed 's/,.*//')
        echo "   CUDA Version: $NVCC_VER"
        if [[ "$NVCC_VER" == 12.8* ]] || [[ "$NVCC_VER" == 12.6* ]]; then
            DEVICE="CU128"
        else
            DEVICE="CU126"
        fi
    fi
fi

echo "   Device: $DEVICE"
bash install.sh --device "$DEVICE" --source HF --download-uvr5
echo "✅ 依赖安装成功"

cd "$SCRIPT_DIR"

# ---- Step 5: 解压数据包 ----
echo ""
echo ">>> Step 5: 解压训练数据..."
if [ -f "data_pack.tar.gz" ]; then
    tar -xzf data_pack.tar.gz
    echo "✅ 数据解压成功"
else
    echo "⚠️  未找到 data_pack.tar.gz"
    echo "   请将数据包上传到: $SCRIPT_DIR/data_pack.tar.gz"
    echo "   然后重新运行此脚本"
    echo ""
    echo "   或者手动下载音频并重新训练:"
    echo "   pip install yt-dlp"
    echo "   yt-dlp --extract-audio --audio-format wav -o 'audio/raw/interview1.%(ext)s' '视频链接'"
fi

# ---- Step 6: 修复路径 ----
echo ""
echo ">>> Step 6: 修复训练脚本路径..."
# 替换 train_pipeline.py 中的路径
PROJ_DIR=$(pwd)
sed -i.bak "s|/Users/baiqin/Desktop/eason-chen|${PROJ_DIR}|g" train_pipeline.py 2>/dev/null || \
    sed -i '' "s|/Users/baiqin/Desktop/eason-chen|${PROJ_DIR}|g" train_pipeline.py
echo "✅ 路径修复完成"

# ---- Step 7: 调整训练参数 ----
echo ""
echo ">>> Step 7: 调整训练参数..."
if [ "$DEVICE" != "CPU" ]; then
    echo "   检测到 GPU，可调大 batch_size 和 fp16"
    echo ""
    echo "   建议修改 train_pipeline.py 中的参数:"
    echo "     - batch_size: 16-32 (根据显存大小)"
    echo "     - fp16_run: True (NVIDIA GPU 支持)"
    echo "     - VERSION: 'v2' (推荐) 或 'v4' (最新)"
fi

echo ""
echo "============================================================"
echo "🎉 服务器部署完成！"
echo "============================================================"
echo ""
echo "下一步操作:"
echo ""
echo "  1. 激活环境:"
echo "     conda activate eason-voice"
echo ""
echo "  2. (可选) 修改训练参数:"
echo "     vim train_pipeline.py"
echo "     # 修改 batch_size, fp16_run 等"
echo ""
echo "  3. 启动训练:"
echo "     python train_pipeline.py"
echo ""
echo "  4. 训练完成后，启动推理:"
echo "     python run_webui.py"
echo "     # 或命令行: python inference.py '你好，我是陈奕迅'"
echo ""
