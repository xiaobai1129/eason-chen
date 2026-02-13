#!/usr/bin/env python3
"""
陈奕迅声音克隆 — 命令行推理脚本
Eason Chan Voice Clone — CLI Inference Script

Usage:
    conda activate eason-voice
    python inference.py "你好，我是陈奕迅" -o output.wav
    python inference.py "大家好" --ref-audio audio/sliced_eason/interview_levue.wav_0001000000_0001200000.wav
"""

import os
import sys
import argparse
import glob
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
GPT_SOVITS_DIR = PROJECT_ROOT / "GPT-SoVITS"

sys.path.insert(0, str(GPT_SOVITS_DIR))
sys.path.insert(0, str(GPT_SOVITS_DIR / "GPT_SoVITS"))
os.chdir(str(GPT_SOVITS_DIR))

# Set environment variables before importing
os.environ["version"] = "v2"
os.environ["is_half"] = "False"


def find_latest_weights():
    """自动查找最新的训练权重"""
    sovits_dirs = ["SoVITS_weights/v2", "SoVITS_weights"]
    gpt_dirs = ["GPT_weights/v2", "GPT_weights"]

    sovits_path = ""
    gpt_path = ""

    for d in sovits_dirs:
        search_dir = GPT_SOVITS_DIR / d
        if search_dir.exists():
            files = sorted(search_dir.glob("eason_chen*"), key=os.path.getmtime, reverse=True)
            if files:
                sovits_path = str(files[0])
                break

    for d in gpt_dirs:
        search_dir = GPT_SOVITS_DIR / d
        if search_dir.exists():
            files = sorted(search_dir.glob("eason_chen*"), key=os.path.getmtime, reverse=True)
            if files:
                gpt_path = str(files[0])
                break

    return sovits_path, gpt_path


def find_ref_audio():
    """自动查找一个参考音频文件"""
    sliced_dir = PROJECT_ROOT / "audio" / "sliced_eason"
    if sliced_dir.exists():
        wavs = sorted(sliced_dir.glob("*.wav"))
        # Pick a file that's medium length (not too short/long)
        for wav in wavs[20:40]:
            file_size = wav.stat().st_size
            if 50000 < file_size < 500000:  # ~1.5s to ~15s at 32kHz 16-bit
                return str(wav)
        if wavs:
            return str(wavs[min(25, len(wavs)-1)])
    return None


def main():
    parser = argparse.ArgumentParser(description="陈奕迅声音克隆 CLI")
    parser.add_argument("text", type=str, help="要合成的文字内容")
    parser.add_argument("-o", "--output", type=str, default="output.wav", help="输出音频文件路径")
    parser.add_argument("--ref-audio", type=str, default=None, help="参考音频路径")
    parser.add_argument("--ref-text", type=str, default=None, help="参考音频对应的文字内容")
    parser.add_argument("--lang", type=str, default="zh", choices=["zh", "en", "ja", "all_zh", "all_ja", "all_en"],
                       help="目标语言 (default: zh)")
    args = parser.parse_args()

    sovits_path, gpt_path = find_latest_weights()

    if not sovits_path or not gpt_path:
        print("❌ 找不到训练好的模型权重！请先运行 train_pipeline.py 完成训练。")
        print(f"   SoVITS: {sovits_path or '未找到'}")
        print(f"   GPT:    {gpt_path or '未找到'}")
        sys.exit(1)

    ref_audio = args.ref_audio or find_ref_audio()
    if not ref_audio:
        print("❌ 找不到参考音频！请使用 --ref-audio 指定。")
        sys.exit(1)

    print("=" * 50)
    print("🎤 陈奕迅声音克隆 CLI")
    print("=" * 50)
    print(f"📝 文本: {args.text}")
    print(f"🔊 参考音频: {ref_audio}")
    print(f"📁 输出: {args.output}")
    print(f"🎯 SoVITS: {sovits_path}")
    print(f"🎯 GPT:    {gpt_path}")
    print()

    # Import and initialize model
    os.environ["gpt_path"] = gpt_path
    os.environ["sovits_path"] = sovits_path
    os.environ["cnhubert_base_path"] = str(GPT_SOVITS_DIR / "GPT_SoVITS" / "pretrained_models" / "chinese-hubert-base")
    os.environ["bert_path"] = str(GPT_SOVITS_DIR / "GPT_SoVITS" / "pretrained_models" / "chinese-roberta-wwm-ext-large")

    print("⏳ 加载模型中...")
    from GPT_SoVITS.inference_webui import change_gpt_weights, change_sovits_weights, get_tts_wav
    import soundfile as sf
    import numpy as np

    change_gpt_weights(gpt_path)
    change_sovits_weights(sovits_path)
    print("✅ 模型加载完成!")

    ref_text = args.ref_text or ""
    ref_lang = "zh"

    print("⏳ 生成语音中...")
    synthesis_result = get_tts_wav(
        ref_wav_path=ref_audio,
        prompt_text=ref_text,
        prompt_language=ref_lang,
        text=args.text,
        text_language=args.lang,
    )

    # Collect audio chunks
    audio_data = []
    sr = None
    for chunk_sr, chunk_data in synthesis_result:
        sr = chunk_sr
        audio_data.append(chunk_data)

    if audio_data and sr:
        full_audio = np.concatenate(audio_data)
        sf.write(args.output, full_audio, sr)
        print(f"✅ 语音已保存到: {args.output}")
        print(f"   采样率: {sr}Hz, 时长: {len(full_audio)/sr:.2f}s")
    else:
        print("❌ 语音生成失败！")
        sys.exit(1)


if __name__ == "__main__":
    main()
