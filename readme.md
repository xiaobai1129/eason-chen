# 🎤 陈奕迅声音克隆 (Eason Chan Voice Clone)

基于 **GPT-SoVITS** 的陈奕迅（Eason Chan）声音克隆项目。输入任意中文文字，以陈奕迅的声音朗读出来。

## 🏗️ 项目结构

```
eason-chen/
├── audio/                      # 音频数据 (data_pack.tar.gz)
│   ├── raw/                    # 原始采访音频 (3段, ~124min)
│   ├── sliced_eason/           # 切割后的音频片段 (1056个)
│   └── asr_output/             # ASR标注结果 (.list)
├── GPT-SoVITS/                 # GPT-SoVITS 框架 (服务器上 git clone)
│   └── logs/eason_chen/        # 训练准备数据 (data_pack.tar.gz)
├── train_pipeline.py           # 🔧 自动化训练流水线
├── run_webui.py                # 🌐 可视化WebUI启动器
├── inference.py                # 💻 命令行推理脚本
├── server_setup.sh             # 🖥️ 服务器一键部署脚本
└── readme.md                   # 📖 本文件
```

---

## 🖥️ 服务器部署指南 (GPU 训练)

### Step 1: 在服务器上克隆仓库

```bash
git clone <你的仓库地址>
cd eason-chen
```

### Step 2: 将数据包上传到服务器

在本地 Mac 上：
```bash
# data_pack.tar.gz 在项目根目录，约 2.3GB
scp data_pack.tar.gz <user>@<server>:~/eason-chen/
```

### Step 3: 运行一键部署

```bash
bash server_setup.sh
```

此脚本会自动：
- 检测 GPU (NVIDIA CUDA)
- 创建 conda 环境 (`eason-voice`, Python 3.10)
- 克隆并安装 GPT-SoVITS + 所有依赖和预训练模型
- 解压训练数据
- 修复路径

### Step 4: (推荐) 调整训练参数

```bash
vim train_pipeline.py
```

针对 **NVIDIA GPU** 建议修改：
```python
# 原始 (macOS M4 16GB 设置)
data["train"]["batch_size"] = 4
data["train"]["fp16_run"] = False

# 推荐 (NVIDIA GPU 设置, 根据显存调整)
data["train"]["batch_size"] = 16    # 24GB显存用16, 40GB+用32
data["train"]["fp16_run"] = True    # NVIDIA GPU 支持半精度
```

同样修改 GPT 训练部分：
```python
data["train"]["batch_size"] = 16
data["train"]["precision"] = "16-mixed"  # 改为混合精度
```

### Step 5: 启动训练

```bash
conda activate eason-voice
python train_pipeline.py
```

训练流水线会自动跳过已完成的步骤（音频切割、ASR、特征提取），直接从模型训练开始。

### Step 6: 训练完成后使用

```bash
# WebUI (浏览器界面)
python run_webui.py
# 访问 http://localhost:9872

# 命令行
python inference.py "你好，我是陈奕迅，欢迎大家"
```

---

## 💻 本地使用 (训练完成后)

```bash
conda activate eason-voice
python run_webui.py          # 打开 http://localhost:9872
python inference.py "你好"    # 命令行生成
```

## 📊 训练数据概况

| 项目 | 数值 |
|------|------|
| 音频来源 | 3段 YouTube 采访 |
| 原始时长 | ~124 分钟 |
| 切割片段 | 1056 个 |
| 有效样本 | 994 个 |
| ASR 引擎 | FunASR (阿里达摩院) |

## ⚠️ 免责声明

本项目仅供学习和研究用途。请勿将生成的语音用于商业目的或冒充他人。
