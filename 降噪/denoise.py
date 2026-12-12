#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
开关站干式变压器声纹识别：降噪步骤（第二阶段第 3 步）

这里的“降噪”照搬干式变压器公开参考数据（Zhang 等 2023，Zenodo 10012005）自带的
Section2 脚本 *_remove_noise_new.m：
  1. 分别读 record CH1~CH32.wav 和 record CH33~CH64.wav，y=[y,y2] 拼成 64 通道；
  2. M=19，取拼接后的第 19 个通道；
  3. data_length = 4096*2 = 8192，NUM = 31，取第 31 段
     XX = target_audio(1+(NUM-1)*data_length : NUM*data_length)（MATLAB 下标从 1 开始）；
  4. fft、fftshift，幅度谱 amp = abs(y)/data_length，只取非负频率一半；
  5. amp_2(f_2<48) = 0;  index_2 = find(f_2>52 & f_2<98); amp_2(index_2) = 0;
  6. 画图。脚本里没有 ifft，也没有 audiowrite。

所以这一步只在幅度谱上把上述频点置零，用于画“频谱对照”。它不产生降噪后的时域声音，
本程序也不写任何 wav。

开关：默认关闭。关闭时输出的幅度谱和处理前逐点相同；只有加 --denoise 才置零。
对照图总是把处理前和处理后并排画出来，方便看开关打开后改了什么。

读文件复用 预处理/preprocess.py 的 preprocess.load，不另写读文件逻辑。
需要 numpy 和 matplotlib 画图与做 fft，Mac 上用 /opt/miniconda3/envs/d2l/bin/python3。
不改原始录音和压缩包。
"""

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
PRE_DIR = os.path.join(PROJECT, "预处理")
PUBLIC = os.path.join(PROJECT, "公开数据")
OUT_DIR = os.path.join(HERE, "输出")
sys.path.insert(0, PRE_DIR)
import preprocess  # noqa: E402

TF_BASE = os.path.join(
    PUBLIC, "解开", "干式变压器",
    "Localization of Mechanical and Electrical Defects in Dry-Type Transformers Using an Optimized Acoustic Imaging Approach",
    "Section2_signal_data_and_analysis_code")

# ---- 数据集脚本里的参数，原样照搬，不改 ----
SCRIPT_CHANNEL = 19          # M=19，拼接成 64 通道后的第 19 个通道
SCRIPT_FFT_LEN = 4096 * 2    # data_length = 4096*2
SCRIPT_SEGMENT = 31          # NUM = 31
ZERO_BELOW_HZ = 48.0         # amp_2(f_2<48) = 0
ZERO_BAND_HZ = (52.0, 98.0)  # index_2 = find(f_2>52 & f_2<98); amp_2(index_2) = 0

# MATLAB audioread 读 16 位 PCM 时除以 32768，归一化到 [-1, 1)
INT16_FULL_SCALE = 32768.0

# 代表工况：干式变压器一个正常、一个异常。机械臂不放进来，原因见 降噪说明.md。
CASES = [
    dict(key="RC", name="干式变压器 额定负载", group="正常",
         path=os.path.join(TF_BASE, "RC", "record CH1~CH32.wav"), join_pair=True),
    dict(key="SL", name="干式变压器 螺丝松动", group="异常",
         path=os.path.join(TF_BASE, "SL", "record CH1~CH32.wav"), join_pair=True),
]


# ------------------------------------------------------------------ 频谱
def script_amplitude_spectrum(x, fs, fft_len=SCRIPT_FFT_LEN, segment=SCRIPT_SEGMENT):
    """
    按 *_remove_noise_new.m 的做法算一段信号的单边幅度谱。
    返回 (频率 Hz, 幅度, 这一段在原信号中的 1 开始起点, 1 开始终点)。
    """
    x = np.asarray(x, dtype=np.float64)
    start_1 = 1 + (segment - 1) * fft_len
    end_1 = segment * fft_len
    if end_1 > len(x):
        raise ValueError("第 %d 段超出信号长度" % segment)
    xx = x[start_1 - 1:end_1]
    y = np.fft.fftshift(np.fft.fft(xx, fft_len))
    f = np.arange(-fft_len // 2, fft_len // 2) * fs / float(fft_len)
    amp = np.abs(y) / fft_len
    half = slice(fft_len // 2, None)   # MATLAB: amp(data_length/2+1:end)
    return f[half], amp[half], start_1, end_1


def zero_mask(freq):
    """数据集脚本置零的频点：f<48，或 52<f<98。"""
    lo, hi = ZERO_BAND_HZ
    return (freq < ZERO_BELOW_HZ) | ((freq > lo) & (freq < hi))


def apply_denoise(freq, amp, enabled=False):
    """
    可开关的降噪步骤，作用在幅度谱上。
    enabled=False（默认）：返回处理前幅度谱的副本，逐点相同。
    enabled=True：把数据集脚本指定的频点幅度置零。
    """
    out = np.array(amp, dtype=np.float64, copy=True)
    if enabled:
        out[zero_mask(freq)] = 0.0
    return out


def load_case(case):
    """用预处理步骤读数据。变压器：合并两半成 64 通道，取第 19 通道。机械臂：单通道。"""
    if case["join_pair"]:
        audio = preprocess.load(case["path"], channels=str(SCRIPT_CHANNEL), join_pair=True)
    else:
        audio = preprocess.load(case["path"])
    raw = np.array(audio.channels[0], dtype=np.float64)
    x = raw / INT16_FULL_SCALE
    return audio, x


def analyze(case, enabled):
    audio, x = load_case(case)
    f, amp, s1, e1 = script_amplitude_spectrum(x, audio.sample_rate)
    out = apply_denoise(f, amp, enabled=enabled)
    return dict(case=case, audio=audio, freq=f, before=amp, output=out,
                after=apply_denoise(f, amp, enabled=True),
                seg_start_1=s1, seg_end_1=e1, enabled=enabled)


# ------------------------------------------------------------------ 输出
def write_csv(results, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["工况", "归类", "频点序号_0开始", "频率_Hz", "处理前幅度", "开关打开后幅度",
                    "数据集脚本是否置零此频点"])
        for r in results:
            z = zero_mask(r["freq"])
            keep = r["freq"] <= 1000.0
            for i in np.where(keep)[0]:
                w.writerow([r["case"]["name"], r["case"]["group"], int(i),
                            "%.6f" % r["freq"][i], "%.9e" % r["before"][i],
                            "%.9e" % r["after"][i], "是" if z[i] else "否"])


def setup_font():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/AssetsV2/com_apple_MobileAsset_Font8/86ba2c91f017a3749571a82f2c6d890ac7ffb2fb.asset/AssetData/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for c in candidates:
        if os.path.exists(c):
            font_manager.fontManager.addfont(c)
            name = font_manager.FontProperties(fname=c).get_name()
            matplotlib.rcParams["font.sans-serif"] = [name, "Arial Unicode MS", "DejaVu Sans"]
            break
    matplotlib.rcParams["axes.unicode_minus"] = False


def draw(results, path):
    setup_font()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    n = len(results)
    fig, axs = plt.subplots(n, 3, figsize=(15.5, 3.3 * n), dpi=130)
    if n == 1:
        axs = axs[None, :]
    blue, red = "#3B6FB6", "#C8403A"

    for r, res in enumerate(results):
        f, b, a = res["freq"], res["before"], res["after"]
        z = zero_mask(f)
        name = "%s（%s）" % (res["case"]["name"], res["case"]["group"])

        axs[r, 0].plot(f / 1000, b, lw=0.6, color=blue)
        axs[r, 1].plot(f / 1000, a, lw=0.6, color=red)
        for k in (0, 1):
            axs[r, 0 + k].set_xlim(-0.6, 24)
            fm = ScalarFormatter(useMathText=True)
            fm.set_powerlimits((0, 0))
            axs[r, k].yaxis.set_major_formatter(fm)
            axs[r, k].set_xlabel("频率（kHz）")
            axs[r, k].set_ylabel("幅度")
        axs[r, 0].set_title("%s：处理前" % name, fontsize=11)
        axs[r, 1].set_title("%s：开关打开后（频谱上置零）" % name, fontsize=11)

        m = f <= 400
        ax = axs[r, 2]
        ax.axvspan(0, ZERO_BELOW_HZ, color="#F4CFCB", alpha=0.55, lw=0)
        ax.axvspan(ZERO_BAND_HZ[0], ZERO_BAND_HZ[1], color="#F4CFCB", alpha=0.55, lw=0)
        ax.plot(f[m], b[m], lw=0.8, color=blue, marker=".", ms=3.5, label="处理前")
        ax.plot(f[m], np.where(z[m], np.nan, a[m]), lw=0.8, color=red, marker=".", ms=3.5,
                label="开关打开后")
        zi = np.where(z & m)[0]
        ax.plot(f[zi], np.zeros_like(zi, dtype=float), ls="none", marker="x", ms=4.5,
                color=red, label="被置零的频点")
        ax.set_xlim(-5, 400)
        ax.set_xlabel("频率（Hz）")
        ax.set_ylabel("幅度")
        fm = ScalarFormatter(useMathText=True)
        fm.set_powerlimits((0, 0))
        ax.yaxis.set_major_formatter(fm)
        ax.set_title("%s：0–400 Hz 局部，前后同一纵轴" % name, fontsize=11)
        ax.legend(fontsize=8.5, loc="upper right")
        ax.text(73, ax.get_ylim()[1] * 0.62, "脚本置零的频点", ha="center", va="center",
                fontsize=8.5, color="#8C2E3A", rotation=90)

    fig.suptitle("频谱对照：处理前（降噪开关关闭）与处理后（降噪开关打开）", fontsize=15, y=0.995)
    fig.text(0.5, 0.012,
             "做法照搬数据集自带脚本 *_remove_noise_new.m：第 19 通道，第 31 段，8192 点 fft，"
             "把 f<48 Hz 和 52<f<98 Hz 的幅度置零（右列粉色区域）。左、中两列纵轴各自缩放。\n"
             "脚本没有 ifft，这里只是频谱对照，没有生成降噪后的时域声音。公开数据只作参考，不能代替现场录音。",
             ha="center", va="bottom", fontsize=9.5, color="#444444")
    fig.tight_layout(rect=(0, 0.075, 1, 0.975))
    fig.savefig(path)
    plt.close(fig)


def originals_md5():
    items = {
        "干式变压器 rar": os.path.join(PROJECT, "干式变压器异常声纹公开参考数据_Zhang2023_Zenodo10012005.rar"),
        "机械臂训练集 zip": os.path.join(PUBLIC, "机械臂_DCASE2024_RoboticArm_train.zip"),
        "机械臂测试集 zip": os.path.join(PUBLIC, "机械臂_DCASE2024_RoboticArm_test.zip"),
    }
    for c in CASES:
        items["解开的 " + c["name"]] = c["path"]
        if c["join_pair"]:
            other = preprocess.pair_path(c["path"])
            if other:
                items["解开的 " + c["name"] + "（另一半通道）"] = other
    return {k: preprocess.md5_of(v) for k, v in items.items()}


def compare(enabled=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    before_md5 = originals_md5()
    off = [analyze(c, False) for c in CASES]
    on = [analyze(c, True) for c in CASES]
    results = off

    fig_path = os.path.join(OUT_DIR, "频谱对照_降噪前后.png")
    csv_path = os.path.join(OUT_DIR, "频谱对照_0到1000Hz频点.csv")
    draw(results, fig_path)
    write_csv(results, csv_path)

    lines = []

    def log(s=""):
        lines.append(s)
        print(s)

    log("降噪步骤运行记录（第二阶段第 3 步）")
    log("本次命令行开关 --denoise：%s" % ("打开" if enabled else "关闭（默认）"))
    log("核对时每个工况都分别按开关关闭和开关打开算了一遍。")
    log("这一步只处理幅度谱，不写 wav。")
    log("")
    for res in results:
        c = res["case"]
        au = res["audio"]
        f = res["freq"]
        z = zero_mask(f)
        res_on = on[results.index(res)]
        log("【%s，%s】" % (c["name"], c["group"]))
        log("  文件：%s" % os.path.relpath(c["path"], PROJECT))
        log("  采样率 %d Hz，读出通道编号 %s，帧数 %d" % (au.sample_rate, au.channel_ids, au.n_frames))
        for note in au.notes:
            log("  预处理说明：%s" % note)
        log("  取段：第 %d 段，原信号第 %d 到第 %d 个采样点（1 开始，含两端），共 %d 点，%.6f 秒到 %.6f 秒"
            % (SCRIPT_SEGMENT, res["seg_start_1"], res["seg_end_1"],
               res["seg_end_1"] - res["seg_start_1"] + 1,
               (res["seg_start_1"] - 1) / au.sample_rate, res["seg_end_1"] / au.sample_rate))
        log("  频率间隔：%.6f Hz" % (au.sample_rate / SCRIPT_FFT_LEN))
        zf = f[z]
        log("  脚本置零的频点 %d 个：%s Hz" % (len(zf), "、".join("%.3f" % v for v in zf)))
        in_gap = (f >= ZERO_BELOW_HZ) & (f <= ZERO_BAND_HZ[0])
        log("  48–52 Hz 之间的频点：%d 个" % int(in_gap.sum()))
        dc = res["before"][0]
        log("  0 Hz 处理前幅度 %.6e，开关打开后 %.6e" % (dc, res["after"][0]))
        nz = (~z) & (f <= 400)
        if nz.any():
            i = np.where(nz)[0][np.argmax(res["before"][nz])]
            log("  0–400 Hz 内未被置零的最大频点：%.3f Hz，幅度 %.6e" % (f[i], res["before"][i]))
        changed = ~np.isclose(res["after"], res["before"])
        log("  开关打开后与处理前不同的频点：%d 个；其中不在脚本置零范围内的：%d 个"
            % (int(changed.sum()), int((changed & ~z).sum())))
        zeroed_nonzero_before = int(((res["before"] != 0) & z).sum())
        log("  被置零的频点里，处理前幅度不为 0 的：%d 个" % zeroed_nonzero_before)
        log("  开关关闭（默认）时，程序输出的幅度谱与处理前逐点相同：%s"
            % ("是" if np.array_equal(res["output"], res["before"]) else "否"))
        log("  开关打开时，程序输出的幅度谱等于按脚本置零后的幅度谱：%s"
            % ("是" if np.array_equal(res_on["output"], res["after"]) else "否"))
        log("")

    after_md5 = originals_md5()
    log("原始数据 md5 核对：")
    for k in before_md5:
        log("  %s：%s %s" % (k, after_md5[k], "未变" if before_md5[k] == after_md5[k] else "变了"))
    wavs = [p for p in os.listdir(OUT_DIR) if p.lower().endswith(".wav")]
    log("降噪/输出/ 里的 wav 文件数：%d" % len(wavs))
    log("")
    log("输出：")
    log("  %s" % os.path.relpath(fig_path, PROJECT))
    log("  %s" % os.path.relpath(csv_path, PROJECT))
    rec = os.path.join(OUT_DIR, "运行记录.txt")
    with open(rec, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print("  " + os.path.relpath(rec, PROJECT))


def main(argv=None):
    p = argparse.ArgumentParser(description="降噪步骤（第二阶段第 3 步）：可开关，只在频谱上处理")
    p.add_argument("command", choices=["compare"], help="compare：画代表工况的频谱对照")
    p.add_argument("--denoise", action="store_true",
                   help="打开降噪开关：在幅度谱上按数据集脚本置零。默认关闭，关闭时输出幅度谱与处理前相同。")
    args = p.parse_args(argv)
    compare(args.denoise)


if __name__ == "__main__":
    main()
