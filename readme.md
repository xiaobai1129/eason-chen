# 🎤 陈奕迅声音克隆 (Eason Chan Voice Clone)

基于 **GPT-SoVITS** 的陈奕迅（Eason Chan）声音克隆项目。输入任意中文文字，以陈奕迅的声音朗读出来。

## 🏗️ 项目结构

```
eason-chen/
├── audio/                      # 音频数据
│   ├── raw/                    # 原始采访音频 (YouTube下载)
│   ├── sliced_eason/           # 自动切割后的音频片段
│   └── asr_output/             # ASR语音识别标注结果
├── GPT-SoVITS/                 # GPT-SoVITS 框架 (git submodule)
│   ├── SoVITS_weights/v2/      # 训练后的 SoVITS 模型
│   ├── GPT_weights/v2/         # 训练后的 GPT 模型
│   └── logs/eason_chen/        # 训练日志与中间文件
├── train_pipeline.py           # 🔧 自动化训练流水线
├── run_webui.py                # 🌐 可视化WebUI启动器
├── inference.py                # 💻 命令行推理脚本
└── readme.md                   # 📖 本文件
```

## 🚀 快速开始

### 前置条件

- macOS (Apple Silicon M1/M2/M3/M4)
- Conda (Miniconda / Anaconda)
- ffmpeg, yt-dlp (通过 Homebrew 安装)

### 1. 激活环境

```bash
conda activate eason-voice
```

### 2. 使用 WebUI（推荐）

```bash
python run_webui.py
```

打开浏览器访问 `http://localhost:9872`，在界面中：
1. 选择参考音频（从 `audio/sliced_eason/` 中选一段）
2. 输入要合成的文字
3. 点击生成，即可听到陈奕迅的声音

### 3. 使用命令行

```bash
# 基本用法
python inference.py "你好，我是陈奕迅，欢迎大家"

# 指定输出路径
python inference.py "大家好" -o hello.wav

# 指定参考音频
python inference.py "今天天气真好" --ref-audio audio/sliced_eason/某个文件.wav
```

## 🔧 从零训练（可选）

如需重新训练模型：

```bash
# 1. 安装依赖（已完成）
cd GPT-SoVITS && bash install.sh --device MPS --source HF --download-uvr5

# 2. 下载音频素材
yt-dlp --extract-audio --audio-format wav "YouTube视频链接" -o audio/raw/名称.wav

# 3. 运行自动化训练
python train_pipeline.py
```

训练流水线自动执行：音频切割 → ASR标注 → 特征提取 → SoVITS训练 → GPT训练

## 📐 技术方案

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| 语音克隆框架 | GPT-SoVITS v2 | 开源、支持中文、少量样本即可微调 |
| 音频来源 | YouTube 采访视频 | yt-dlp 下载，提取说话音频 |
| ASR 语音识别 | FunASR (阿里达摩院) | 自动标注训练数据 |
| 推理界面 | Gradio WebUI | 浏览器可视化界面 |
| 训练平台 | macOS Apple Silicon | MPS 加速 |

## 📊 训练数据

- **来源**：3 段陈奕迅采访视频（YouTube）
- **总时长**：~124 分钟原始音频
- **训练片段**：1056 个切割片段，994 个有效训练样本
- **训练配置**：SoVITS 8 epochs + GPT 15 epochs

## ⚠️ 免责声明

本项目仅供学习和研究用途。请勿将生成的语音用于商业目的或冒充他人。请遵守当地法律法规。

## 📝 License

本项目的代码部分遵循 MIT License。GPT-SoVITS 框架遵循其原始许可协议。
