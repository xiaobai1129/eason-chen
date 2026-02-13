#!/usr/bin/env python3
"""
陈奕迅声音克隆 — WebUI 启动器
Eason Chan Voice Clone — WebUI Launcher

启动 GPT-SoVITS 推理 WebUI，加载训练好的陈奕迅语音模型。

Usage:
    conda activate eason-voice
    python run_webui.py
"""

import os
import sys
import glob
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
GPT_SOVITS_DIR = PROJECT_ROOT / "GPT-SoVITS"

# Add GPT-SoVITS to path
sys.path.insert(0, str(GPT_SOVITS_DIR))
sys.path.insert(0, str(GPT_SOVITS_DIR / "GPT_SoVITS"))
os.chdir(str(GPT_SOVITS_DIR))


def find_latest_weights():
    """自动查找最新的训练权重"""
    sovits_dirs = ["SoVITS_weights/v2", "SoVITS_weights_v2/v2", "SoVITS_weights"]
    gpt_dirs = ["GPT_weights/v2", "GPT_weights_v2/v2", "GPT_weights"]

    sovits_path = ""
    gpt_path = ""

    # Find latest SoVITS weights
    for d in sovits_dirs:
        search_dir = GPT_SOVITS_DIR / d
        if search_dir.exists():
            files = sorted(search_dir.glob("eason_chen*"), key=os.path.getmtime, reverse=True)
            if files:
                sovits_path = str(files[0])
                break

    # Find latest GPT weights
    for d in gpt_dirs:
        search_dir = GPT_SOVITS_DIR / d
        if search_dir.exists():
            files = sorted(search_dir.glob("eason_chen*"), key=os.path.getmtime, reverse=True)
            if files:
                gpt_path = str(files[0])
                break

    return sovits_path, gpt_path


def main():
    sovits_path, gpt_path = find_latest_weights()

    print("=" * 60)
    print("🎤 陈奕迅声音克隆 — WebUI")
    print("🎤 Eason Chan Voice Clone — WebUI")
    print("=" * 60)

    if sovits_path:
        print(f"✅ SoVITS model: {sovits_path}")
        os.environ["sovits_path"] = sovits_path
    else:
        print("⚠️  No SoVITS weights found. Using default pretrained model.")

    if gpt_path:
        print(f"✅ GPT model: {gpt_path}")
        os.environ["gpt_path"] = gpt_path
    else:
        print("⚠️  No GPT weights found. Using default pretrained model.")

    # Set environment variables for inference
    os.environ["cnhubert_base_path"] = str(GPT_SOVITS_DIR / "GPT_SoVITS" / "pretrained_models" / "chinese-hubert-base")
    os.environ["bert_path"] = str(GPT_SOVITS_DIR / "GPT_SoVITS" / "pretrained_models" / "chinese-roberta-wwm-ext-large")
    os.environ["is_half"] = "False"
    os.environ["infer_ttswebui"] = "9872"
    os.environ["is_share"] = "False"
    os.environ["version"] = "v2"

    print(f"\n🌐 WebUI will start at: http://localhost:9872")
    print("Press Ctrl+C to stop.\n")

    # Import and run inference webui
    from GPT_SoVITS import inference_webui
    inference_webui.app.launch(
        server_name="0.0.0.0",
        server_port=9872,
        share=False,
    )


if __name__ == "__main__":
    main()
