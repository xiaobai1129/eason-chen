#!/usr/bin/env python3
"""
陈奕迅声音克隆 — 自动化训练流水线
Eason Chan Voice Clone — Automated Training Pipeline

此脚本自动执行 GPT-SoVITS 的完整训练流水线：
1. 音频切割（将长音频切成 3-10 秒片段）
2. ASR 语音识别（自动标注文本）
3. 文本分词与特征提取 (1-get-text)
4. 语音自监督特征提取 (2-get-hubert-wav32k)
5. 语义 Token 提取 (3-get-semantic)
6. SoVITS 训练
7. GPT 训练

Usage:
    conda activate eason-voice
    cd /Users/baiqin/Desktop/eason-chen/GPT-SoVITS
    python ../train_pipeline.py
"""

import os
import sys
import json
import yaml
import subprocess
import shutil
from pathlib import Path

# ===== 配置 =====
PROJECT_ROOT = Path("/Users/baiqin/Desktop/eason-chen")
GPT_SOVITS_DIR = PROJECT_ROOT / "GPT-SoVITS"
AUDIO_RAW_DIR = PROJECT_ROOT / "audio" / "raw"
AUDIO_SLICED_DIR = PROJECT_ROOT / "audio" / "sliced_eason"
AUDIO_DENOISED_DIR = PROJECT_ROOT / "audio" / "denoised_eason"

EXP_NAME = "eason_chen"
VERSION = "v2"  # Use v2 for better compatibility on macOS
PYTHON_EXEC = sys.executable

# GPT-SoVITS directories
EXP_ROOT = GPT_SOVITS_DIR / "logs"
EXP_DIR = EXP_ROOT / EXP_NAME

# Pretrained model paths
PRETRAINED_SOVITS_G = str(GPT_SOVITS_DIR / "GPT_SoVITS" / "pretrained_models" / "gsv-v2final-pretrained" / "s2G2333k.pth")
PRETRAINED_SOVITS_D = str(GPT_SOVITS_DIR / "GPT_SoVITS" / "pretrained_models" / "gsv-v2final-pretrained" / "s2D2333k.pth")
PRETRAINED_GPT = str(GPT_SOVITS_DIR / "GPT_SoVITS" / "pretrained_models" / "gsv-v2final-pretrained" / "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt")
BERT_DIR = str(GPT_SOVITS_DIR / "GPT_SoVITS" / "pretrained_models" / "chinese-roberta-wwm-ext-large")
SSL_DIR = str(GPT_SOVITS_DIR / "GPT_SoVITS" / "pretrained_models" / "chinese-hubert-base")
S2G_PATH = PRETRAINED_SOVITS_G
SV_PATH = str(GPT_SOVITS_DIR / "GPT_SoVITS" / "pretrained_models" / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt")


def run_cmd(cmd, cwd=None, env=None):
    """运行命令并打印输出"""
    print(f"\n{'='*60}")
    print(f"Running: {cmd}")
    print(f"{'='*60}")

    full_env = os.environ.copy()
    # Ensure GPT-SoVITS is in PYTHONPATH so all sub-scripts can find modules
    gpt_sovits_pkg = str(GPT_SOVITS_DIR / "GPT_SoVITS")
    full_env["PYTHONPATH"] = str(GPT_SOVITS_DIR) + ":" + gpt_sovits_pkg + ":" + full_env.get("PYTHONPATH", "")
    if env:
        full_env.update(env)

    result = subprocess.run(
        cmd, shell=True, cwd=cwd or str(GPT_SOVITS_DIR),
        env=full_env, text=True
    )
    if result.returncode != 0:
        print(f"⚠️  Command exited with code {result.returncode}")
        return False
    return True


def step1_slice_audio():
    """Step 1: 音频切割"""
    print("\n" + "🔪 " * 20)
    print("Step 1: 音频切割 (Audio Slicing)")
    print("🔪 " * 20)

    os.makedirs(str(AUDIO_SLICED_DIR), exist_ok=True)

    # 使用 GPT-SoVITS 的 slice_audio 工具
    cmd = (
        f'"{PYTHON_EXEC}" -s tools/slice_audio.py '
        f'"{AUDIO_RAW_DIR}" '  # 输入目录
        f'"{AUDIO_SLICED_DIR}" '  # 输出目录
        f'-34 '     # threshold (dB)
        f'4000 '    # min_length (ms)
        f'300 '     # min_interval (ms)
        f'10 '      # hop_size (ms)
        f'500 '     # max_sil_kept (ms)
        f'0.9 '     # max (normalized)
        f'0.25 '    # alpha
        f'0 '       # i_part
        f'1'        # n_parts
    )
    success = run_cmd(cmd)
    if not success:
        print("❌ Audio slicing failed!")
        return False

    # 统计切割结果
    wav_files = list(Path(AUDIO_SLICED_DIR).rglob("*.wav"))
    print(f"✅ Audio slicing complete! {len(wav_files)} clips generated.")
    return True


def step2_denoise():
    """Step 2: 音频降噪 (Optional)"""
    print("\n" + "🔇 " * 20)
    print("Step 2: 音频降噪 (Audio Denoising)")
    print("🔇 " * 20)

    os.makedirs(str(AUDIO_DENOISED_DIR), exist_ok=True)

    cmd = (
        f'"{PYTHON_EXEC}" -s tools/cmd-denoise.py '
        f'-i "{AUDIO_SLICED_DIR}" '
        f'-o "{AUDIO_DENOISED_DIR}" '
        f'-p float32'
    )
    success = run_cmd(cmd)
    if not success:
        print("⚠️  Denoising had issues, using sliced audio directly")
        # Fall back to sliced audio
        return True

    wav_files = list(Path(AUDIO_DENOISED_DIR).rglob("*.wav"))
    print(f"✅ Denoising complete! {len(wav_files)} clips processed.")
    return True


def step3_asr():
    """Step 3: ASR 自动语音识别"""
    print("\n" + "🗣️ " * 20)
    print("Step 3: ASR 自动语音识别 (Automatic Speech Recognition)")
    print("🗣️ " * 20)

    # 确定输入目录（优先使用降噪后的音频）
    inp_dir = str(AUDIO_DENOISED_DIR) if AUDIO_DENOISED_DIR.exists() and list(AUDIO_DENOISED_DIR.rglob("*.wav")) else str(AUDIO_SLICED_DIR)
    asr_opt_dir = str(PROJECT_ROOT / "audio" / "asr_output")
    os.makedirs(asr_opt_dir, exist_ok=True)

    # 使用 FunASR 进行中文语音识别
    cmd = (
        f'"{PYTHON_EXEC}" -s tools/asr/funasr_asr.py '
        f'-i "{inp_dir}" '
        f'-o "{asr_opt_dir}" '
        f'-s large '
        f'-l zh '
        f'-p float32'
    )
    success = run_cmd(cmd)
    if not success:
        print("⚠️  FunASR failed, trying Faster Whisper...")
        cmd = (
            f'"{PYTHON_EXEC}" -s tools/asr/fwhisper_asr.py '
            f'-i "{inp_dir}" '
            f'-o "{asr_opt_dir}" '
            f'-s large '
            f'-l zh '
            f'-p float32'
        )
        success = run_cmd(cmd)

    if not success:
        print("❌ ASR failed!")
        return False

    # 找到生成的 .list 文件
    list_files = list(Path(asr_opt_dir).glob("*.list"))
    if list_files:
        print(f"✅ ASR complete! Generated: {list_files[0]}")
        return str(list_files[0])
    else:
        print("❌ No .list file generated!")
        return False


def step4_prepare_1a(asr_list_path):
    """Step 4: 文本分词与特征提取 (1-get-text)"""
    print("\n" + "📝 " * 20)
    print("Step 4: 文本分词与特征提取 (Text tokenization & Feature extraction)")
    print("📝 " * 20)

    inp_wav_dir = str(AUDIO_DENOISED_DIR) if AUDIO_DENOISED_DIR.exists() and list(AUDIO_DENOISED_DIR.rglob("*.wav")) else str(AUDIO_SLICED_DIR)
    opt_dir = str(EXP_DIR)
    os.makedirs(opt_dir, exist_ok=True)

    env = {
        "inp_text": asr_list_path,
        "inp_wav_dir": inp_wav_dir,
        "exp_name": EXP_NAME,
        "opt_dir": opt_dir,
        "bert_pretrained_dir": BERT_DIR,
        "is_half": "False",
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": "0",
    }

    cmd = f'"{PYTHON_EXEC}" -s GPT_SoVITS/prepare_datasets/1-get-text.py'
    success = run_cmd(cmd, env=env)

    if success:
        # Merge partial results
        txt_path = f"{opt_dir}/2-name2text-0.txt"
        final_path = f"{opt_dir}/2-name2text.txt"
        if os.path.exists(txt_path):
            shutil.move(txt_path, final_path)
            with open(final_path, "r", encoding="utf8") as f:
                lines = f.read().strip("\n").split("\n")
            print(f"✅ Step 4 complete! {len(lines)} text entries processed.")
        else:
            print("⚠️  No text output file found")
            return False
    return success


def step5_prepare_1b(asr_list_path):
    """Step 5: 语音自监督特征提取 (2-get-hubert-wav32k)"""
    print("\n" + "🎵 " * 20)
    print("Step 5: 语音自监督特征提取 (Hubert feature extraction)")
    print("🎵 " * 20)

    inp_wav_dir = str(AUDIO_DENOISED_DIR) if AUDIO_DENOISED_DIR.exists() and list(AUDIO_DENOISED_DIR.rglob("*.wav")) else str(AUDIO_SLICED_DIR)
    opt_dir = str(EXP_DIR)

    env = {
        "inp_text": asr_list_path,
        "inp_wav_dir": inp_wav_dir,
        "exp_name": EXP_NAME,
        "opt_dir": opt_dir,
        "cnhubert_base_dir": SSL_DIR,
        "sv_path": SV_PATH,
        "is_half": "False",
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": "0",
    }

    cmd = f'"{PYTHON_EXEC}" -s GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py'
    success = run_cmd(cmd, env=env)

    if success:
        print("✅ Step 5 complete! Hubert features extracted.")
    return success


def step6_prepare_1c(asr_list_path):
    """Step 6: 语义 Token 提取 (3-get-semantic)"""
    print("\n" + "🧠 " * 20)
    print("Step 6: 语义 Token 提取 (Semantic token extraction)")
    print("🧠 " * 20)

    opt_dir = str(EXP_DIR)
    config_file = "GPT_SoVITS/configs/s2.json"

    env = {
        "inp_text": asr_list_path,
        "exp_name": EXP_NAME,
        "opt_dir": opt_dir,
        "pretrained_s2G": S2G_PATH,
        "s2config_path": config_file,
        "is_half": "False",
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": "0",
    }

    cmd = f'"{PYTHON_EXEC}" -s GPT_SoVITS/prepare_datasets/3-get-semantic.py'
    success = run_cmd(cmd, env=env)

    if success:
        # Merge results
        sem_path = f"{opt_dir}/6-name2semantic-0.tsv"
        final_path = f"{opt_dir}/6-name2semantic.tsv"
        if os.path.exists(sem_path):
            with open(sem_path, "r", encoding="utf8") as f:
                content = f.read().strip("\n").split("\n")
            with open(final_path, "w", encoding="utf8") as f:
                f.write("item_name\tsemantic_audio\n" + "\n".join(content) + "\n")
            os.remove(sem_path)
        print("✅ Step 6 complete! Semantic tokens extracted.")
    return success


def step7_train_sovits(asr_list_path):
    """Step 7: SoVITS 训练"""
    print("\n" + "🏋️ " * 20)
    print("Step 7: SoVITS 训练 (SoVITS Training)")
    print("🏋️ " * 20)

    inp_wav_dir = str(AUDIO_DENOISED_DIR) if AUDIO_DENOISED_DIR.exists() and list(AUDIO_DENOISED_DIR.rglob("*.wav")) else str(AUDIO_SLICED_DIR)
    s2_dir = str(EXP_DIR)

    # 读取并修改配置
    config_file = str(GPT_SOVITS_DIR / "GPT_SoVITS" / "configs" / "s2.json")
    with open(config_file, "r") as f:
        data = json.loads(f.read())

    os.makedirs(f"{s2_dir}/logs_s2_{VERSION}", exist_ok=True)

    data["train"]["fp16_run"] = False
    data["train"]["batch_size"] = 4  # Lower for 16GB M4
    data["train"]["epochs"] = 8
    data["train"]["text_low_lr_rate"] = 0.4
    data["train"]["pretrained_s2G"] = PRETRAINED_SOVITS_G
    data["train"]["pretrained_s2D"] = PRETRAINED_SOVITS_D
    data["train"]["if_save_latest"] = True
    data["train"]["if_save_every_weights"] = True
    data["train"]["save_every_epoch"] = 4
    data["train"]["gpu_numbers"] = "0"
    data["model"]["version"] = VERSION
    data["data"]["exp_dir"] = s2_dir
    data["s2_ckpt_dir"] = s2_dir
    data["save_weight_dir"] = str(GPT_SOVITS_DIR / "SoVITS_weights" / VERSION)
    data["name"] = EXP_NAME
    data["version"] = VERSION

    os.makedirs(str(GPT_SOVITS_DIR / "SoVITS_weights" / VERSION), exist_ok=True)

    tmp_config = str(GPT_SOVITS_DIR / "TEMP" / "tmp_s2.json")
    os.makedirs(os.path.dirname(tmp_config), exist_ok=True)
    with open(tmp_config, "w") as f:
        f.write(json.dumps(data))

    cmd = f'"{PYTHON_EXEC}" -s GPT_SoVITS/s2_train.py --config "{tmp_config}"'
    success = run_cmd(cmd)

    if success:
        print("✅ Step 7 complete! SoVITS training finished.")
    return success


def step8_train_gpt(asr_list_path):
    """Step 8: GPT 训练"""
    print("\n" + "🤖 " * 20)
    print("Step 8: GPT 训练 (GPT Training)")
    print("🤖 " * 20)

    s1_dir = str(EXP_DIR)

    # 读取并修改配置
    config_file = str(GPT_SOVITS_DIR / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml")
    with open(config_file, "r") as f:
        data = yaml.load(f.read(), Loader=yaml.FullLoader)

    os.makedirs(f"{s1_dir}/logs_s1", exist_ok=True)

    data["train"]["precision"] = "32"
    data["train"]["batch_size"] = 4  # Lower for 16GB M4
    data["train"]["epochs"] = 15
    data["pretrained_s1"] = PRETRAINED_GPT
    data["train"]["save_every_n_epoch"] = 5
    data["train"]["if_save_every_weights"] = True
    data["train"]["if_save_latest"] = True
    data["train"]["if_dpo"] = False
    data["train"]["half_weights_save_dir"] = str(GPT_SOVITS_DIR / "GPT_weights" / VERSION)
    data["train"]["exp_name"] = EXP_NAME
    data["train_semantic_path"] = f"{s1_dir}/6-name2semantic.tsv"
    data["train_phoneme_path"] = f"{s1_dir}/2-name2text.txt"
    data["output_dir"] = f"{s1_dir}/logs_s1_{VERSION}"

    os.makedirs(str(GPT_SOVITS_DIR / "GPT_weights" / VERSION), exist_ok=True)
    os.makedirs(f"{s1_dir}/logs_s1_{VERSION}", exist_ok=True)

    os.environ["_CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["hz"] = "25hz"

    tmp_config = str(GPT_SOVITS_DIR / "TEMP" / "tmp_s1.yaml")
    with open(tmp_config, "w") as f:
        f.write(yaml.dump(data, default_flow_style=False))

    cmd = f'"{PYTHON_EXEC}" -s GPT_SoVITS/s1_train.py --config_file "{tmp_config}"'
    success = run_cmd(cmd)

    if success:
        print("✅ Step 8 complete! GPT training finished.")
    return success


def main():
    print("=" * 60)
    print("🎤 陈奕迅声音克隆 — 自动化训练流水线")
    print("🎤 Eason Chan Voice Clone — Automated Training Pipeline")
    print("=" * 60)

    # Make sure we're in GPT-SoVITS directory
    os.chdir(str(GPT_SOVITS_DIR))

    # Check if previous steps were already completed
    existing_slices = list(AUDIO_SLICED_DIR.rglob("*.wav")) if AUDIO_SLICED_DIR.exists() else []
    existing_asr = list((PROJECT_ROOT / "audio" / "asr_output").glob("*.list")) if (PROJECT_ROOT / "audio" / "asr_output").exists() else []

    # Step 1: Slice audio
    if existing_slices:
        print(f"⏭️  Skipping Step 1: {len(existing_slices)} sliced clips already exist.")
    else:
        if not step1_slice_audio():
            print("❌ Pipeline failed at Step 1")
            return

    # Step 2: Denoise (optional, may fail on macOS)
    step2_denoise()

    # Step 3: ASR
    if existing_asr:
        asr_list_path = str(existing_asr[0])
        print(f"⏭️  Skipping Step 3: ASR output already exists at {asr_list_path}")
    else:
        asr_result = step3_asr()
        if not asr_result:
            print("❌ Pipeline failed at Step 3")
            return
        asr_list_path = asr_result

    # Step 4: 1-get-text
    if not step4_prepare_1a(asr_list_path):
        print("❌ Pipeline failed at Step 4")
        return

    # Step 5: 2-get-hubert-wav32k
    if not step5_prepare_1b(asr_list_path):
        print("❌ Pipeline failed at Step 5")
        return

    # Step 6: 3-get-semantic
    if not step6_prepare_1c(asr_list_path):
        print("❌ Pipeline failed at Step 6")
        return

    # Step 7: SoVITS Training
    if not step7_train_sovits(asr_list_path):
        print("❌ Pipeline failed at Step 7")
        return

    # Step 8: GPT Training
    if not step8_train_gpt(asr_list_path):
        print("❌ Pipeline failed at Step 8")
        return

    print("\n" + "🎉 " * 20)
    print("🎉 All training steps complete!")
    print("🎉 " * 20)
    print(f"\nModel weights saved to:")
    print(f"  SoVITS: {GPT_SOVITS_DIR / 'SoVITS_weights' / VERSION}")
    print(f"  GPT:    {GPT_SOVITS_DIR / 'GPT_weights' / VERSION}")
    print(f"\nTo run inference, use:")
    print(f"  python ../run_webui.py")


if __name__ == "__main__":
    main()
