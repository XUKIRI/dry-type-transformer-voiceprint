#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
开关站干式变压器声纹识别：特征提取步骤（第二阶段第 4 步）

输入：预处理后的声音，读文件复用 预处理/preprocess.py 的 preprocess.load。
输出三类特征：
  1. 波形：选定通道的整段时域信号。幅值 = 16 位整数 / 32768（与 降噪/denoise.py 相同，
     对应 MATLAB audioread 读 16 位 PCM 的归一化）。
  2. 频谱：按数据集自带脚本 *_remove_noise_new.m 的做法，对一个 8192 点的段做
     fft、fftshift，amp = abs(y)/8192，只取非负频率一半。直接调用 降噪/denoise.py 的
     script_amplitude_spectrum，保证和降噪步骤是同一套算法。
     干式变压器默认取第 31 段（脚本 NUM = 31）。
  3. 时频谱：把整段从第 1 个采样点起，按 8192 点一段、首尾相接、不重叠地切开，
     每一段都按上面同一套做法算单边幅度谱，按时间顺序排成矩阵。
     不加窗函数、不重叠、末尾不足 8192 点的部分不用、不补零。
     这样第 31 段的频谱就是时频谱的第 31 列。

降噪开关：接到频谱和时频谱的幅度上，调用 降噪/denoise.py 的 apply_denoise，默认关闭。
波形不受降噪开关影响，因为降噪步骤没有还原出降噪后的时域声音。

参数出处见 特征提取说明.md。本程序不改原始录音和压缩包，输出都是派生文件，只写到 特征提取/输出/。
需要 numpy 和 matplotlib，Mac 上用 /opt/miniconda3/envs/d2l/bin/python3 运行。
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
PRE_DIR = os.path.join(PROJECT, "预处理")
DEN_DIR = os.path.join(PROJECT, "降噪")
PUBLIC = os.path.join(PROJECT, "公开数据")
OUT_DIR = os.path.join(HERE, "输出")
sys.path.insert(0, PRE_DIR)
sys.path.insert(0, DEN_DIR)
import preprocess  # noqa: E402
import denoise  # noqa: E402

TF_BASE = denoise.TF_BASE

# ---- 固定参数 ----
FFT_LEN = denoise.SCRIPT_FFT_LEN          # 8192，脚本 data_length = 4096*2
TF_SCRIPT_SEGMENT = denoise.SCRIPT_SEGMENT  # 31，脚本 NUM = 31
TF_SCRIPT_CHANNEL = denoise.SCRIPT_CHANNEL  # 19，脚本 M = 19
INT16_FULL_SCALE = denoise.INT16_FULL_SCALE

# 样例：每类各一套。机械臂用测试集，标签来自 公开数据/标签/ground_truth_data_RoboticArm_section_00_test.csv
SAMPLES = [
    dict(key="干式变压器_额定负载_正常", name="干式变压器 额定负载", group="正常", device="transformer",
         path=os.path.join(TF_BASE, "RC", "record CH1~CH32.wav"), join_pair=True,
         label_note="清单归类：正常"),
    dict(key="干式变压器_螺丝松动_异常", name="干式变压器 螺丝松动", group="异常", device="transformer",
         path=os.path.join(TF_BASE, "SL", "record CH1~CH32.wav"), join_pair=True,
         label_note="清单归类：异常"),
    dict(key="机械臂_测试_正常", name="机械臂 测试集 section_00_0000", group="正常", device="arm", spectrum_segment=1,
         path=os.path.join(PUBLIC, "解开", "机械臂", "测试", "RoboticArm", "test", "section_00_0000.wav"),
         join_pair=False, label_note="测试集标签 0（正常）"),
    dict(key="机械臂_测试_异常", name="机械臂 测试集 section_00_0003", group="异常", device="arm", spectrum_segment=1,
         path=os.path.join(PUBLIC, "解开", "机械臂", "测试", "RoboticArm", "test", "section_00_0003.wav"),
         join_pair=False, label_note="测试集标签 1（异常）"),
]


# ------------------------------------------------------------------ 读取
def load_signal(path, device, channel=None):
    """
    用预处理步骤读声音，保留原采样率、不切段。
    干式变压器：join_pair 合成 64 通道，默认取第 19 通道（脚本 M=19）。
    机械臂：单通道。
    返回 (audio, x, 通道编号, 读取方式说明)。
    """
    if device == "transformer":
        ch = TF_SCRIPT_CHANNEL if channel is None else int(channel)
        audio = preprocess.load(path, channels=str(ch), join_pair=True)
        how = "join_pair 合成 64 通道后取第 %d 通道" % ch
    else:
        audio = preprocess.load(path, channels=None if channel is None else str(channel))
        if audio.n_channels != 1:
            raise ValueError("机械臂应为单通道，读到 %d 个通道" % audio.n_channels)
        how = "单通道文件，直接读取"
    raw = np.asarray(audio.channels[0], dtype=np.float64)
    x = raw / INT16_FULL_SCALE
    return audio, x, int(audio.channel_ids[0]), how


# ------------------------------------------------------------------ 三类特征
def waveform(x, fs, start_s=0.0):
    t = start_s + np.arange(len(x)) / float(fs)
    return t, np.asarray(x, dtype=np.float64)


def block_spectra(x, fs, denoise_enabled=False):
    """
    从第 1 个采样点起，按 FFT_LEN 点一段、首尾相接、不重叠地切开，
    每段按数据集脚本的做法算单边幅度谱。
    返回 (频率, 矩阵[频点, 段], 段信息列表)。
    """
    n = len(x)
    n_blocks = n // FFT_LEN
    if n_blocks < 1:
        raise ValueError("信号不足 %d 点，算不了一个完整段" % FFT_LEN)
    cols, segs = [], []
    freq = None
    for k in range(1, n_blocks + 1):
        f, amp, s1, e1 = denoise.script_amplitude_spectrum(x, fs, fft_len=FFT_LEN, segment=k)
        amp_out = denoise.apply_denoise(f, amp, enabled=denoise_enabled)
        freq = f
        cols.append(amp_out)
        segs.append(dict(segment=k, start_1=s1, end_1=e1,
                         start_s=(s1 - 1) / float(fs), end_s=e1 / float(fs)))
    mat = np.stack(cols, axis=1)
    tail = n - n_blocks * FFT_LEN
    return freq, mat, segs, tail


def extract(path, device, channel=None, spectrum_segment=None, denoise_enabled=False):
    """
    计算三类特征。
    spectrum_segment=None：用脚本的第 31 段。录音不足 31 段时报错，需要显式指定存在的段。
    """
    audio, x, ch, how = load_signal(path, device, channel)
    fs = audio.sample_rate
    t, w = waveform(x, fs, audio.start_s)
    freq, mat, segs, tail = block_spectra(x, fs, denoise_enabled=denoise_enabled)
    n_blocks = mat.shape[1]

    if spectrum_segment is None:
        spectrum_segment = TF_SCRIPT_SEGMENT
    k = int(spectrum_segment)
    if k < 1 or k > n_blocks:
        raise ValueError("第 %d 段不存在：这段录音只有 %d 个完整的 %d 点段。"
                         "请用 spectrum_segment 指定一个存在的段。" % (k, n_blocks, FFT_LEN))
    spec = mat[:, k - 1]
    spec_seg_info = segs[k - 1]
    if k == TF_SCRIPT_SEGMENT:
        spec_rule = "第 %d 段（数据集脚本 NUM = 31）" % k
    else:
        spec_rule = "第 %d 段（程序样例取法，不是数据集或论文给出的段号）" % k

    return dict(audio=audio, fs=fs, channel=ch, how=how,
                wave_t=t, wave=w,
                freq=freq, spectrum=spec, spectrum_segment=spectrum_segment,
                spectrum_rule=spec_rule, spectrum_seg_info=spec_seg_info,
                tf_freq=freq, tf=mat, tf_segs=segs, n_blocks=n_blocks, tail=tail,
                denoise_enabled=denoise_enabled)


# ------------------------------------------------------------------ 画图
def setup_font():
    denoise.setup_font()


# 画图显示用的设置，不是特征的计算参数。保存的 npz、csv 都是线性幅度。
TF_DB_RANGE = 80.0            # 时频谱颜色范围：本图最大 dB 往下 80 dB
SPEC_DB_RANGE = 100.0        # 频谱纵轴范围：本图最大 dB 往下 100 dB


def amp_to_db(a):
    a = np.asarray(a, dtype=np.float64)
    with np.errstate(divide="ignore"):
        return 20.0 * np.log10(a)


def draw_sample(res, case, path):
    setup_font()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    fig, axs = plt.subplots(3, 1, figsize=(10.5, 11.2), dpi=130)
    blue = "#3B6FB6"
    fs = res["fs"]
    name = "%s（%s）" % (case["name"], case["group"])

    # 波形
    ax = axs[0]
    ax.plot(res["wave_t"], res["wave"], lw=0.4, color=blue)
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("幅度（16 位整数 / 32768）")
    ax.set_xlim(res["wave_t"][0], res["wave_t"][-1])
    fm = ScalarFormatter(useMathText=True)
    fm.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(fm)
    info = res["spectrum_seg_info"]
    if info is not None:
        ax.axvspan(info["start_s"], info["end_s"], color="#F4CFCB", alpha=0.8, lw=0,
                   label="频谱所用的第 %d 段" % info["segment"])
        ax.legend(fontsize=8.5, loc="upper right")
    ax.set_title("波形：整段，%.6f 秒，采样率 %d Hz，第 %d 通道" % (
        len(res["wave"]) / float(fs), fs, res["channel"]), fontsize=11)

    # 频谱：纵轴用 dB，dB = 20*log10(幅度 / 1)，参考幅度 1 是 16 位满量程归一化后的幅度 1。
    # 线性幅度下 0 Hz 附近的大幅值会把其余频点压在底线上。保存的 npz、csv 仍是线性幅度。
    ax = axs[1]
    spec_db = amp_to_db(res["spectrum"])
    ax.plot(res["freq"] / 1000.0, spec_db, lw=0.6, color=blue)
    ax.set_xlim(-0.3, fs / 2000.0)
    top = float(np.nanmax(spec_db[np.isfinite(spec_db)]))
    ax.set_ylim(top - SPEC_DB_RANGE, top + 5)
    ax.set_xlabel("频率（kHz）")
    ax.set_ylabel("幅度（dB）\n20·log10(幅度 / 1)")
    ax.set_title("频谱：%s，%d 点 fft，单边幅度谱，纵轴为 dB，范围为本图最大值往下 %d dB" % (
        res["spectrum_rule"], FFT_LEN, SPEC_DB_RANGE), fontsize=11)

    # 时频谱
    ax = axs[2]
    segs = res["tf_segs"]
    t_edges = np.array([s["start_s"] for s in segs] + [segs[-1]["end_s"]])
    df = fs / float(FFT_LEN)
    f_edges = np.concatenate([res["tf_freq"] - df / 2.0, [res["tf_freq"][-1] + df / 2.0]]) / 1000.0
    # 颜色用 dB，否则 0 Hz 附近的大幅值会把其余部分压成一片暗色。保存的数值仍是线性幅度。
    tf_db = amp_to_db(res["tf"])
    vmax = float(np.nanmax(tf_db))
    mesh = ax.pcolormesh(t_edges, f_edges, tf_db, shading="flat", cmap="viridis",
                         vmin=vmax - TF_DB_RANGE, vmax=vmax)
    ax.set_ylim(0, fs / 2000.0)
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("频率（kHz）")
    cb = fig.colorbar(mesh, ax=ax, pad=0.01)
    cb.set_label("幅度（dB，20·log10(幅度 / 1)）\n颜色范围：本图最大值往下 %d dB" % TF_DB_RANGE)
    if info is not None:
        ax.axvline(info["start_s"], color="#C8403A", lw=0.8, ls="--")
        ax.axvline(info["end_s"], color="#C8403A", lw=0.8, ls="--")
    ax.set_title("时频谱：%d 个完整的 %d 点段，首尾相接、不重叠、不加窗；末尾 %d 点未用" % (
        res["n_blocks"], FFT_LEN, res["tail"]), fontsize=11)

    fig.suptitle("派生样例：%s 的波形、频谱、时频谱" % name, fontsize=15, y=0.995)
    den_txt = "打开" if res["denoise_enabled"] else "关闭（默认）"
    fig.text(0.5, 0.008,
             "派生文件，由 特征提取/features.py 从公开录音算出，原始录音未改动。降噪开关：%s。\n"
             "这张图只用来说明三类特征能算出来，不是正常与异常的对比结论。\n"
             "每张样例图的纵轴和颜色范围按本图数据缩放，不同样例图之间没有统一。公开数据只作参考，不能代替现场录音。"
             % den_txt,
             ha="center", va="bottom", fontsize=9.5, color="#444444")
    fig.tight_layout(rect=(0, 0.065, 1, 0.975))
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ 保存数值
def save_npz(res, case, path):
    segs = res["tf_segs"]
    np.savez_compressed(
        path,
        waveform_time_s=res["wave_t"],
        waveform_amp=res["wave"],
        spectrum_freq_hz=res["freq"],
        spectrum_amp=res["spectrum"],
        tf_freq_hz=res["tf_freq"],
        tf_segment_start_s=np.array([s["start_s"] for s in segs]),
        tf_segment_end_s=np.array([s["end_s"] for s in segs]),
        tf_amp=res["tf"],
        meta=json.dumps(dict(
            derived=True, sample=case["name"], group=case["group"],
            source=os.path.relpath(case["path"], PROJECT),
            sample_rate_hz=res["fs"], channel=res["channel"], read=res["how"],
            fft_len=FFT_LEN, spectrum_rule=res["spectrum_rule"],
            n_blocks=res["n_blocks"], unused_tail_samples=res["tail"],
            denoise_enabled=res["denoise_enabled"],
        ), ensure_ascii=False),
    )


def save_spectrum_csv(res, case, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["频点序号_0开始", "频率_Hz", "幅度"])
        for i in range(len(res["freq"])):
            w.writerow([i, "%.6f" % res["freq"][i], "%.9e" % res["spectrum"][i]])


# ------------------------------------------------------------------ 原始数据核对
def originals_md5():
    items = {
        "干式变压器 rar": os.path.join(PROJECT, "干式变压器异常声纹公开参考数据_Zhang2023_Zenodo10012005.rar"),
        "机械臂训练集 zip": os.path.join(PUBLIC, "机械臂_DCASE2024_RoboticArm_train.zip"),
        "机械臂测试集 zip": os.path.join(PUBLIC, "机械臂_DCASE2024_RoboticArm_test.zip"),
    }
    for c in SAMPLES:
        items["解开的 " + c["name"]] = c["path"]
        if c["join_pair"]:
            other = preprocess.pair_path(c["path"])
            if other:
                items["解开的 " + c["name"] + "（另一半通道）"] = other
    return {k: preprocess.md5_of(v) for k, v in items.items()}


# ------------------------------------------------------------------ 样例
def samples(denoise_enabled=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    before = originals_md5()
    lines = []

    def log(s=""):
        lines.append(s)
        print(s)

    log("特征提取步骤运行记录（第二阶段第 4 步）")
    log("降噪开关：%s" % ("打开" if denoise_enabled else "关闭（默认）"))
    log("固定参数：fft 点数 %d；干式变压器通道 %d（合成 64 通道后），频谱段第 %d 段；"
        "时频谱按 %d 点一段首尾相接、不重叠、不加窗。" % (FFT_LEN, TF_SCRIPT_CHANNEL, TF_SCRIPT_SEGMENT, FFT_LEN))
    log("")

    outputs = []
    results = {}
    for case in SAMPLES:
        res = extract(case["path"], case["device"], spectrum_segment=case.get("spectrum_segment"),
                      denoise_enabled=denoise_enabled)
        results[case["key"]] = res
        base = "派生_" + case["key"]
        fig = os.path.join(OUT_DIR, base + "_波形频谱时频谱.png")
        npz = os.path.join(OUT_DIR, base + "_特征.npz")
        csvp = os.path.join(OUT_DIR, base + "_频谱.csv")
        draw_sample(res, case, fig)
        save_npz(res, case, npz)
        save_spectrum_csv(res, case, csvp)
        outputs += [fig, npz, csvp]

        au = res["audio"]
        log("【%s，%s】" % (case["name"], case["group"]))
        log("  文件：%s" % os.path.relpath(case["path"], PROJECT))
        log("  标签：%s" % case["label_note"])
        log("  读取：%s；采样率 %d Hz，通道 %d，帧数 %d，时长 %.6f 秒"
            % (res["how"], res["fs"], res["channel"], au.n_frames, au.n_frames / float(au.sample_rate)))
        log("  波形：%d 个点，幅度范围 %.6e 到 %.6e" % (len(res["wave"]), res["wave"].min(), res["wave"].max()))
        log("  时频谱：%d 个完整段，每段 %d 点 = %.6f 秒；末尾未用 %d 点；频率间隔 %.6f Hz；矩阵形状（频点, 段）= %s"
            % (res["n_blocks"], FFT_LEN, FFT_LEN / float(res["fs"]), res["tail"],
               res["fs"] / float(FFT_LEN), tuple(res["tf"].shape)))
        log("  频谱：%s" % res["spectrum_rule"])
        info = res["spectrum_seg_info"]
        if info is not None:
            log("    这一段是原信号第 %d 到第 %d 个采样点（1 开始，含两端），%.6f 秒到 %.6f 秒"
                % (info["start_1"], info["end_1"], info["start_s"], info["end_s"]))
            same = np.array_equal(res["spectrum"], res["tf"][:, info["segment"] - 1])
            log("    频谱与时频谱第 %d 列逐点相同：%s" % (info["segment"], "是" if same else "否"))
        i = int(np.argmax(res["spectrum"]))
        log("  频谱最大频点：%.3f Hz，幅度 %.6e" % (res["freq"][i], res["spectrum"][i]))
        for p in (fig, npz, csvp):
            log("  输出：%s" % os.path.relpath(p, PROJECT))
        log("")

    # 与降噪步骤的频谱核对（干式变压器，开关关闭）
    log("与 降噪/denoise.py 的频谱核对（第 19 通道，第 31 段，8192 点）：")
    for c in denoise.CASES:
        d = denoise.analyze(c, False)
        key = "干式变压器_额定负载_正常" if c["key"] == "RC" else "干式变压器_螺丝松动_异常"
        r = extract(c["path"], "transformer", denoise_enabled=False)
        ok_f = np.array_equal(d["freq"], r["freq"])
        ok_a = np.array_equal(d["before"], r["spectrum"])
        log("  %s：频率轴相同 %s，幅度谱与降噪步骤“处理前”逐点相同 %s"
            % (c["name"], "是" if ok_f else "否", "是" if ok_a else "否"))
    # 开关关闭时与打开降噪的差别只在脚本置零的频点
    for case in SAMPLES[:2]:
        off = extract(case["path"], case["device"], denoise_enabled=False)
        on = extract(case["path"], case["device"], denoise_enabled=True)
        z = denoise.zero_mask(off["freq"])
        diff_spec = off["spectrum"] != on["spectrum"]
        diff_tf = off["tf"] != on["tf"]
        log("  %s：开关打开后，频谱中改变的频点 %d 个（都在脚本置零范围内：%s）；时频谱中改变的位置 %d 个（都在脚本置零范围内：%s）；波形不变：%s"
            % (case["name"], int(diff_spec.sum()), "是" if not (diff_spec & ~z).any() else "否",
               int(diff_tf.sum()), "是" if not (diff_tf & ~z[:, None]).any() else "否",
               "是" if np.array_equal(off["wave"], on["wave"]) else "否"))
    log("")

    after = originals_md5()
    log("原始数据 md5 核对：")
    for k in before:
        log("  %s：%s %s" % (k, after[k], "未变" if before[k] == after[k] else "变了"))
    wavs = [p for p in os.listdir(OUT_DIR) if p.lower().endswith(".wav")]
    log("特征提取/输出/ 里的 wav 文件数：%d" % len(wavs))

    rec = os.path.join(OUT_DIR, "运行记录.txt")
    with open(rec, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print("  " + os.path.relpath(rec, PROJECT))


def one(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    res = extract(args.wav, args.device, channel=args.channel,
                  spectrum_segment=args.segment, denoise_enabled=args.denoise)
    case = dict(key=args.name, name=args.name, group=args.group, path=args.wav)
    base = "派生_" + args.name
    fig = os.path.join(OUT_DIR, base + "_波形频谱时频谱.png")
    npz = os.path.join(OUT_DIR, base + "_特征.npz")
    csvp = os.path.join(OUT_DIR, base + "_频谱.csv")
    draw_sample(res, case, fig)
    save_npz(res, case, npz)
    save_spectrum_csv(res, case, csvp)
    for p in (fig, npz, csvp):
        print(os.path.relpath(p, PROJECT))


def main(argv=None):
    p = argparse.ArgumentParser(description="特征提取步骤（第二阶段第 4 步）：波形、频谱、时频谱")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("samples", help="生成四套样例：干式变压器额定负载、螺丝松动，机械臂测试正常、异常")
    s.add_argument("--denoise", action="store_true", help="打开降噪开关（默认关闭）")
    o = sub.add_parser("one", help="对一个 wav 提取三类特征")
    o.add_argument("wav")
    o.add_argument("--device", choices=["transformer", "arm"], required=True,
                   help="transformer：干式变压器，合成 64 通道后取第 19 通道；arm：机械臂单通道")
    o.add_argument("--channel", type=int, default=None, help="指定通道编号（1 开始）")
    o.add_argument("--segment", type=int, default=None, help="频谱用第几段（1 开始）")
    o.add_argument("--name", default="单个文件", help="输出文件名里的名字")
    o.add_argument("--group", default="", help="正常 / 异常，只写进图题")
    o.add_argument("--denoise", action="store_true", help="打开降噪开关（默认关闭）")
    args = p.parse_args(argv)
    if args.command == "samples":
        samples(args.denoise)
    else:
        one(args)


if __name__ == "__main__":
    main()
