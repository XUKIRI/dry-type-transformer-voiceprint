#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
开关站干式变压器声纹识别：正常与异常的频谱和声学特征对比（第二阶段第 5 步）

用的是第 4 步 特征提取/features.py 的同一套特征，直接调用 features.extract：
  波形：选定通道整段，幅值 = 16 位整数 / 32768。
  频谱：数据集脚本做法，8192 点 fft，amp = abs/8192，单边。
        干式变压器合成 64 通道后第 19 通道、第 31 段；机械臂测试集取第 1 段。
  时频谱：8192 点一段，首尾相接、不重叠、不加窗，末尾不足 8192 点不用。
降噪开关：默认关闭，本程序不开。

同一组对比图里：
  波形纵轴：五种（或两类）里绝对值最大的幅度，上下对称。
  频谱纵轴（dB）：这一组里频谱 dB 的最大值往上 5 dB、往下 SPEC_DB_RANGE dB。
  时频谱颜色（dB）：这一组里时频谱 dB 的最大值，往下 TF_DB_RANGE dB。
dB = 20·log10(幅度 / 1)，参考幅度 1 是按 32768 归一化后的幅度 1。dB 只是画图显示方式。

机械臂平均谱：
  平均幅度谱：同一类 100 段录音，各自取第 1 段的单边幅度谱（线性幅度），逐频点取算术平均。
  图上画 20·log10(平均幅度)。
  平均时频谱：同一类 100 段录音，各自的时频谱（15 个完整段，线性幅度）按段序号对齐，
              对同一（频点，段）位置的线性幅度取算术平均。图上画 20·log10(平均幅度)。
  阴影：同一类 100 段各自的幅度换成 dB 后，逐频点的第 10 和第 90 百分位。只表示这 100 段的分散程度，不是置信区间。

机械臂代表段：
  正常 section_00_0000、异常 section_00_0003，就是第 4 步特征提取的两段样例。
  另加按规则挑的四段：测试集按源域、目标域分开，在每一组（源域正常、源域异常、目标域正常、目标域异常，各 50 段）里，
  算每段录音 15 个完整段的总功率之和（不含 0 Hz），取排在中间的那一段（第 25 小）。

本程序不改原始录音和压缩包，输出都是派生文件，只写到 对比/输出/。
运行：/opt/miniconda3/envs/d2l/bin/python3 compare.py
"""

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
FEAT_DIR = os.path.join(PROJECT, "特征提取")
PUBLIC = os.path.join(PROJECT, "公开数据")
OUT_DIR = os.path.join(HERE, "输出")
sys.path.insert(0, FEAT_DIR)
import features  # noqa: E402

denoise = features.denoise
preprocess = features.preprocess
TF_BASE = features.TF_BASE
FFT_LEN = features.FFT_LEN

TF_DB_RANGE = features.TF_DB_RANGE      # 80 dB，沿用第 4 步样例图的显示范围
SPEC_DB_RANGE = features.SPEC_DB_RANGE  # 100 dB，沿用第 4 步样例图的显示范围
ARM_SEGMENT = 1                          # 机械臂频谱取第 1 段，程序样例取法

NORMAL_COLOR = "#1B6B5A"
ABNORMAL_COLOR = "#B23A3A"

TF_CASES = [
    dict(key="RC", name="额定负载", group="正常"),
    dict(key="FanNormal", name="风机正常", group="正常"),
    dict(key="FanFoObjIn", name="风机异物侵入", group="异常"),
    dict(key="SL", name="螺丝松动", group="异常"),
    dict(key="PD", name="局部放电", group="异常"),
]

ARM_TEST_DIR = os.path.join(PUBLIC, "解开", "机械臂", "测试", "RoboticArm", "test")
ARM_LABEL_CSV = os.path.join(PUBLIC, "标签", "ground_truth_data_RoboticArm_section_00_test.csv")
ARM_ATTR_CSV = os.path.join(PUBLIC, "标签", "ground_truth_attributes_RoboticArm_section_00_test.csv")
ARM_SAMPLE = {0: "section_00_0000.wav", 1: "section_00_0003.wav"}


def amp_to_db(a):
    return features.amp_to_db(a)


def gcolor(group):
    return NORMAL_COLOR if group == "正常" else ABNORMAL_COLOR


def tf_edges(res):
    segs = res["tf_segs"]
    t_edges = np.array([s["start_s"] for s in segs] + [segs[-1]["end_s"]])
    df = res["fs"] / float(FFT_LEN)
    f_edges = np.concatenate([res["tf_freq"] - df / 2.0, [res["tf_freq"][-1] + df / 2.0]]) / 1000.0
    return t_edges, f_edges


# ------------------------------------------------------------------ 数据
def load_transformer():
    out = []
    for c in TF_CASES:
        path = os.path.join(TF_BASE, c["key"], "record CH1~CH32.wav")
        res = features.extract(path, "transformer", spectrum_segment=31, denoise_enabled=False)
        out.append(dict(case=dict(c, path=path), res=res))
    return out


def load_arm_labels():
    lab, att = {}, {}
    with open(ARM_LABEL_CSV, encoding="utf-8-sig", newline="") as fp:
        for r in csv.reader(fp):
            if len(r) >= 2 and r[1] in ("0", "1"):
                lab[r[0]] = int(r[1])
    with open(ARM_ATTR_CSV, encoding="utf-8-sig", newline="") as fp:
        for r in csv.reader(fp):
            if len(r) >= 2:
                att[r[0]] = r[1]
    return lab, att


def clip_total_level_db(res):
    """一段录音 15 个完整段的总功率之和（不含 0 Hz），换成 dB。只用于挑代表段。"""
    tf = res["tf"]
    return float(10.0 * np.log10((tf[1:] ** 2).sum()))


def load_arm():
    lab, att = load_arm_labels()
    groups = {0: [], 1: []}
    for fn in sorted(lab):
        res = features.extract(os.path.join(ARM_TEST_DIR, fn), "arm",
                               spectrum_segment=ARM_SEGMENT, denoise_enabled=False)
        a = att.get(fn, "")
        domain = "source" if "source" in a else ("target" if "target" in a else "?")
        groups[lab[fn]].append(dict(file=fn, label=lab[fn], domain=domain, attr=a, res=res,
                                    level_db=clip_total_level_db(res)))
    return groups


def pick_median_level(items):
    """按总功率从小到大排，取中间那一段：n 段时取第 n//2 个（0 开始），即第 n//2+1 小。"""
    order = sorted(items, key=lambda d: (d["level_db"], d["file"]))
    return order[len(order) // 2]


# ------------------------------------------------------------------ 画图共用
def set_wave_ylim(ax, wmax):
    ax.set_ylim(-wmax * 1.05, wmax * 1.05)


def mark_segment(ax, res, on_wave=True):
    info = res["spectrum_seg_info"]
    ax.axvspan(info["start_s"], info["end_s"], color="#F4CFCB", alpha=0.8 if on_wave else 0.0, lw=0)
    if not on_wave:
        ax.axvline(info["start_s"], color="#C8403A", lw=0.8, ls="--")
        ax.axvline(info["end_s"], color="#C8403A", lw=0.8, ls="--")


def draw_spec(ax, res, smax, color):
    db = amp_to_db(res["spectrum"])
    ax.plot(res["freq"] / 1000.0, db, lw=0.5, color=color)
    ax.set_xlim(0, res["fs"] / 2000.0)
    ax.set_ylim(smax - SPEC_DB_RANGE, smax + 5)


def draw_tf(fig, ax, t_edges, f_edges, tf_db, vmax, fs):
    """只画时频谱，不带颜色条。同一行共用一个颜色条，由 add_row_colorbar 加。"""
    mesh = ax.pcolormesh(t_edges, f_edges, tf_db, shading="flat", cmap="viridis",
                         vmin=vmax - TF_DB_RANGE, vmax=vmax)
    ax.set_ylim(0, fs / 2000.0)
    return mesh


def add_row_colorbar(fig, mesh, axes, label):
    # 在整张图右侧单独留出的位置放颜色条，不挤占最后一列
    pos = axes[-1].get_position()
    cax = fig.add_axes([0.962, pos.y0, 0.009, pos.height])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label(label + "\n颜色范围：本组最大 dB 往下 %d dB" % TF_DB_RANGE, fontsize=9)
    cb.ax.tick_params(labelsize=8)
    return cb


def column_header(ax, text, group):
    ax.set_title(text, fontsize=12.5, color=gcolor(group), fontweight="bold", pad=8)


# ------------------------------------------------------------------ 干式变压器
def transformer_figure(T, path):
    features.setup_font()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    n = len(T)
    wmax = max(float(np.abs(d["res"]["wave"]).max()) for d in T)
    smax = max(float(amp_to_db(d["res"]["spectrum"]).max()) for d in T)
    tmax = max(float(amp_to_db(d["res"]["tf"]).max()) for d in T)
    tend = max(float(d["res"]["wave_t"][-1]) for d in T)

    fig, axs = plt.subplots(3, n, figsize=(4.3 * n, 12.6), dpi=130, sharex="row", sharey="row")
    for j, d in enumerate(T):
        c, r = d["case"], d["res"]
        col = gcolor(c["group"])
        info = r["spectrum_seg_info"]

        ax = axs[0, j]
        ax.plot(r["wave_t"], r["wave"], lw=0.3, color="#2F5597")
        ax.axvspan(info["start_s"], info["end_s"], color="#F4CFCB", alpha=0.8, lw=0)
        set_wave_ylim(ax, wmax)
        ax.set_xlim(0, tend)
        column_header(ax, "%s（%s）" % (c["name"], c["group"]), c["group"])
        fm = ScalarFormatter(useMathText=True)
        fm.set_powerlimits((0, 0))
        ax.yaxis.set_major_formatter(fm)
        ax.set_xlabel("时间（秒）")

        ax = axs[1, j]
        draw_spec(ax, r, smax, "#2F5597")
        ax.set_xlabel("频率（kHz）")

        ax = axs[2, j]
        t_edges, f_edges = tf_edges(r)
        mesh = draw_tf(fig, ax, t_edges, f_edges, amp_to_db(r["tf"]), tmax, r["fs"])
        ax.axvline(info["start_s"], color="#C8403A", lw=0.8, ls="--")
        ax.axvline(info["end_s"], color="#C8403A", lw=0.8, ls="--")
        ax.set_xlabel("时间（秒）")
    add_row_colorbar(fig, mesh, axs[2, :], "幅度（dB）")

    axs[0, 0].set_ylabel("波形\n幅度（16 位整数 / 32768）")
    axs[1, 0].set_ylabel("频谱 第 31 段\n幅度（dB）")
    axs[2, 0].set_ylabel("时频谱\n频率（kHz）")

    fig.suptitle("派生对比图：干式变压器五种工况的波形、频谱、时频谱（两种正常，三种异常）", fontsize=16, y=0.985)
    fig.text(0.5, 0.006,
             "同一套特征：合成 64 通道后第 19 通道；频谱取第 31 段（数据集脚本 NUM = 31），8192 点 fft，单边幅度谱；"
             "时频谱按 8192 点一段首尾相接、不重叠、不加窗。降噪开关：关闭。\n"
             "同一行共用纵轴，时频谱共用颜色范围：波形纵轴按五种里绝对值最大的幅度上下对称；"
             "频谱纵轴为本组最大 dB 往下 %d dB，时频谱颜色为本组最大 dB 往下 %d dB。粉色和红色虚线标出频谱所用的第 31 段。\n"
             "派生文件，由 对比/compare.py 从公开录音算出，原始录音未改动。公开参考数据，不能代替现场录音，也不能据此说现场能检出故障。"
             % (SPEC_DB_RANGE, TF_DB_RANGE),
             ha="center", va="bottom", fontsize=9.5, color="#444444")
    fig.tight_layout(rect=(0, 0.06, 0.95, 0.965))
    fig.savefig(path)
    plt.close(fig)
    return dict(wmax=wmax, smax=smax, tmax=tmax)


# ------------------------------------------------------------------ 机械臂平均
def arm_average(groups):
    out = {}
    for g in (0, 1):
        S = np.stack([d["res"]["spectrum"] for d in groups[g]], axis=0)      # (段数, 频点)
        T = np.stack([d["res"]["tf"] for d in groups[g]], axis=0)            # (段数, 频点, 段)
        out[g] = dict(
            n=S.shape[0],
            spec_mean_amp=S.mean(axis=0),
            spec_p10_db=np.percentile(amp_to_db(S), 10, axis=0),
            spec_p90_db=np.percentile(amp_to_db(S), 90, axis=0),
            tf_mean_amp=T.mean(axis=0),
        )
    return out


def arm_average_figure(groups, avg, path):
    features.setup_font()
    import matplotlib.pyplot as plt

    ref = groups[0][0]["res"]
    f = ref["freq"]
    fs = ref["fs"]
    names = {0: "正常（标签 0）", 1: "异常（标签 1）"}
    colors = {0: NORMAL_COLOR, 1: ABNORMAL_COLOR}

    smax = max(float(max(amp_to_db(avg[g]["spec_mean_amp"]).max(), avg[g]["spec_p90_db"].max())) for g in (0, 1))
    tmax = max(float(amp_to_db(avg[g]["tf_mean_amp"]).max()) for g in (0, 1))

    fig = plt.figure(figsize=(16, 11.5), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.28, wspace=0.16)
    ax0 = fig.add_subplot(gs[0, :])
    for g in (0, 1):
        ax0.fill_between(f / 1000.0, avg[g]["spec_p10_db"], avg[g]["spec_p90_db"],
                         color=colors[g], alpha=0.18, lw=0,
                         label="%s 各段 dB 的第 10 到第 90 百分位" % names[g])
    for g in (0, 1):
        ax0.plot(f / 1000.0, amp_to_db(avg[g]["spec_mean_amp"]), lw=1.0, color=colors[g],
                 label="%s 第 1 段平均幅度谱，%d 段" % (names[g], avg[g]["n"]))
    ax0.set_xlim(0, fs / 2000.0)
    ax0.set_ylim(smax - SPEC_DB_RANGE, smax + 5)
    ax0.set_xlabel("频率（kHz）")
    ax0.set_ylabel("幅度（dB）")
    ax0.legend(fontsize=9, loc="upper right", ncol=2)
    ax0.set_title("频谱：每段录音取第 1 个 8192 点段（程序样例取法），同类 100 段逐频点平均线性幅度", fontsize=12)

    t_edges, f_edges = tf_edges(ref)
    bottom_axes = []
    for j, g in enumerate((0, 1)):
        ax = fig.add_subplot(gs[1, j])
        mesh = draw_tf(fig, ax, t_edges, f_edges, amp_to_db(avg[g]["tf_mean_amp"]), tmax, fs)
        ax.axvline(t_edges[1], color="#C8403A", lw=0.8, ls="--")
        ax.set_xlabel("时间（秒）")
        ax.set_ylabel("频率（kHz）")
        bottom_axes.append(ax)
        ax.set_title("平均时频谱：%s，%d 段按段序号对齐后平均线性幅度" % (names[g], avg[g]["n"]),
                     fontsize=12, color=colors[g])
    add_row_colorbar(fig, mesh, bottom_axes, "平均幅度（dB）")

    fig.suptitle("派生对比图：机械臂测试集正常与异常的平均谱、平均时频谱", fontsize=16, y=0.975)
    fig.text(0.5, 0.006,
             "平均幅度谱：同一类 100 段录音，各自取第 1 段的单边幅度谱（8192 点 fft，线性幅度），逐频点取算术平均，画 20·log10(平均幅度)。\n"
             "平均时频谱：同一类 100 段录音的时频谱（8192 点一段，首尾相接、不重叠、不加窗，每段 15 个完整段）按段序号对齐，"
             "对同一位置的线性幅度取算术平均。红色虚线是频谱所用第 1 段的结束位置。\n"
             "上下两行的 dB 纵轴、两张时频谱的颜色范围在本图内统一：频谱纵轴为本图最大 dB 往下 %d dB，颜色为本图最大 dB 往下 %d dB。"
             "阴影只表示同一类 100 段的分散程度，不是置信区间，没有做统计检验。降噪开关：关闭。\n"
             "公开参考数据，机械臂不是变压器，不能代替现场录音，也不能据此说现场能检出故障。"
             % (SPEC_DB_RANGE, TF_DB_RANGE),
             ha="center", va="bottom", fontsize=9.5, color="#444444")
    fig.tight_layout(rect=(0, 0.125, 0.95, 0.955))
    fig.savefig(path)
    plt.close(fig)
    return dict(smax=smax, tmax=tmax)


# ------------------------------------------------------------------ 机械臂代表段
def arm_rep_figure(reps, path):
    features.setup_font()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    n = len(reps)
    wmax = max(float(np.abs(d["res"]["wave"]).max()) for d in reps)
    smax = max(float(amp_to_db(d["res"]["spectrum"]).max()) for d in reps)
    tmax = max(float(amp_to_db(d["res"]["tf"]).max()) for d in reps)
    tend = max(float(d["res"]["wave_t"][-1]) for d in reps)

    fig, axs = plt.subplots(3, n, figsize=(3.9 * n, 12.2), dpi=130, sharex="row", sharey="row")
    for j, d in enumerate(reps):
        r = d["res"]
        group = "正常" if d["label"] == 0 else "异常"
        info = r["spectrum_seg_info"]
        ax = axs[0, j]
        ax.plot(r["wave_t"], r["wave"], lw=0.3, color="#2F5597")
        ax.axvspan(info["start_s"], info["end_s"], color="#F4CFCB", alpha=0.8, lw=0)
        set_wave_ylim(ax, wmax)
        ax.set_xlim(0, tend)
        column_header(ax, "%s\n%s" % (d["file"].replace(".wav", ""), d["pick"]), group)
        fm = ScalarFormatter(useMathText=True)
        fm.set_powerlimits((0, 0))
        ax.yaxis.set_major_formatter(fm)
        ax.set_xlabel("时间（秒）")

        ax = axs[1, j]
        draw_spec(ax, r, smax, "#2F5597")
        ax.set_xlabel("频率（kHz）")

        ax = axs[2, j]
        t_edges, f_edges = tf_edges(r)
        mesh = draw_tf(fig, ax, t_edges, f_edges, amp_to_db(r["tf"]), tmax, r["fs"])
        ax.axvline(info["end_s"], color="#C8403A", lw=0.8, ls="--")
        ax.set_xlabel("时间（秒）")
    add_row_colorbar(fig, mesh, axs[2, :], "幅度（dB）")

    axs[0, 0].set_ylabel("波形\n幅度（16 位整数 / 32768）")
    axs[1, 0].set_ylabel("频谱 第 1 段\n幅度（dB）")
    axs[2, 0].set_ylabel("时频谱\n频率（kHz）")

    fig.suptitle("派生对比图：机械臂测试集正常与异常的代表段（单段，不是平均）", fontsize=16, y=0.985)
    fig.text(0.5, 0.006,
             "每列是一段录音。频谱取第 1 个 8192 点段（程序样例取法，不是数据集或论文给出的段号），粉色和红色虚线标出第 1 段。\n"
             "前两列是第 4 步特征提取用过的样例。后四列按规则挑：按源域、目标域和标签分成四组，各 50 段，"
             "每段算 15 个完整段的总功率之和（不含 0 Hz），取排在中间的那一段。\n"
             "同一行共用纵轴，时频谱共用颜色范围：波形纵轴按六段里绝对值最大的幅度上下对称；"
             "频谱纵轴为本组最大 dB 往下 %d dB，时频谱颜色为本组最大 dB 往下 %d dB。降噪开关：关闭。\n"
             "公开参考数据，机械臂不是变压器，不能代替现场录音，也不能据此说现场能检出故障。"
             % (SPEC_DB_RANGE, TF_DB_RANGE),
             ha="center", va="bottom", fontsize=9.5, color="#444444")
    fig.tight_layout(rect=(0, 0.075, 0.95, 0.955))
    fig.savefig(path)
    plt.close(fig)
    return dict(wmax=wmax, smax=smax, tmax=tmax)


# ------------------------------------------------------------------ 数值
TF_BANDS = [(0, 48), (48, 100), (100, 500), (500, 1000), (1000, 5000), (5000, 10000), (10000, 24000.1)]
ARM_BANDS = [(0, 100), (100, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000.1)]


def band_fraction_db(freq, power, bands):
    """各频带功率占全部功率（不含 0 Hz）的比例，以及各频带功率的 dB。"""
    idx = np.arange(len(freq))
    tot = power[1:].sum()
    frac, db = [], []
    for a, b in bands:
        m = (freq >= a) & (freq < b) & (idx > 0)
        p = power[m].sum()
        frac.append(p / tot)
        db.append(10 * np.log10(p) if p > 0 else float("-inf"))
    return frac, db


def band_name(a, b):
    b2 = int(round(b)) if b < 24000 else 24000
    if b > 8000 and b < 8001:
        b2 = 8000
    return "%d–%d Hz" % (a, b2)


def write_transformer_csv(T, path):
    f = T[0]["res"]["freq"]
    with open(path, "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["频点序号_0开始", "频率_Hz"] + ["%s_%s_第31段幅度" % (d["case"]["name"], d["case"]["group"]) for d in T])
        for i in range(len(f)):
            w.writerow([i, "%.6f" % f[i]] + ["%.9e" % d["res"]["spectrum"][i] for d in T])


def write_arm_avg_csv(avg, f, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["频点序号_0开始", "频率_Hz",
                    "正常100段_第1段平均幅度", "正常100段_第1段dB第10百分位", "正常100段_第1段dB第90百分位",
                    "异常100段_第1段平均幅度", "异常100段_第1段dB第10百分位", "异常100段_第1段dB第90百分位"])
        for i in range(len(f)):
            w.writerow([i, "%.6f" % f[i]] +
                       ["%.9e" % avg[0]["spec_mean_amp"][i], "%.4f" % avg[0]["spec_p10_db"][i], "%.4f" % avg[0]["spec_p90_db"][i],
                        "%.9e" % avg[1]["spec_mean_amp"][i], "%.4f" % avg[1]["spec_p10_db"][i], "%.4f" % avg[1]["spec_p90_db"][i]])


# ------------------------------------------------------------------ 原始数据核对
def originals_md5(groups):
    items = {
        "干式变压器 rar": os.path.join(PROJECT, "干式变压器异常声纹公开参考数据_Zhang2023_Zenodo10012005.rar"),
        "机械臂训练集 zip": os.path.join(PUBLIC, "机械臂_DCASE2024_RoboticArm_train.zip"),
        "机械臂测试集 zip": os.path.join(PUBLIC, "机械臂_DCASE2024_RoboticArm_test.zip"),
    }
    for c in TF_CASES:
        p = os.path.join(TF_BASE, c["key"], "record CH1~CH32.wav")
        items["解开的 干式变压器 " + c["name"]] = p
        other = preprocess.pair_path(p)
        if other:
            items["解开的 干式变压器 " + c["name"] + "（另一半通道）"] = other
    for g in (0, 1):
        for d in groups[g]:
            items["解开的 机械臂 测试集 " + d["file"]] = os.path.join(ARM_TEST_DIR, d["file"])
    return {k: preprocess.md5_of(v) for k, v in items.items()}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = []

    def log(s=""):
        lines.append(s)
        print(s)

    log("正常与异常对比运行记录（第二阶段第 5 步）")
    log("降噪开关：关闭（默认）")
    log("特征：第 4 步 特征提取/features.py 的 features.extract。fft 8192 点；干式变压器合成 64 通道后第 19 通道、第 31 段；机械臂第 1 段。")
    log("")

    groups = load_arm()
    before = originals_md5(groups)

    # ---- 干式变压器
    T = load_transformer()
    fig1 = os.path.join(OUT_DIR, "派生_干式变压器_五种工况_波形频谱时频谱对比.png")
    sc = transformer_figure(T, fig1)
    csv1 = os.path.join(OUT_DIR, "派生_干式变压器_五种工况_第31段频谱.csv")
    write_transformer_csv(T, csv1)

    log("【干式变压器五种工况】")
    log("  共用刻度：波形纵轴 ±%.3e；频谱纵轴 %.1f 到 %.1f dB；时频谱颜色 %.1f 到 %.1f dB"
        % (sc["wmax"] * 1.05, sc["smax"] - SPEC_DB_RANGE, sc["smax"] + 5, sc["tmax"] - TF_DB_RANGE, sc["tmax"]))
    for d in T:
        c, r = d["case"], d["res"]
        w = r["wave"]
        nb = r["n_blocks"]
        b = w[:nb * FFT_LEN].reshape(nb, FFT_LEN)
        brms = np.sqrt((b ** 2).mean(axis=1))
        f = r["freq"]
        ta_power = (r["tf"] ** 2).mean(axis=1)
        s_power = r["spectrum"] ** 2
        m = f >= 5
        frac_s, _ = band_fraction_db(f, s_power, TF_BANDS)
        frac_t, db_t = band_fraction_db(f, ta_power, TF_BANDS)
        log("  %s（%s）：%s" % (c["name"], c["group"], os.path.relpath(c["path"], PROJECT)))
        log("    采样率 %d Hz，第 %d 通道，%d 个采样点，%.6f 秒；时频谱 %d 个完整段，末尾未用 %d 点；频谱取%s"
            % (r["fs"], r["channel"], len(w), len(w) / float(r["fs"]), nb, r["tail"], r["spectrum_rule"]))
        log("    波形：整段 RMS %.3e（%.1f dB），绝对值最大 %.3e；各段 RMS 最大/最小 %.2f 倍（%.1f dB）"
            % (np.sqrt((w ** 2).mean()), 20 * np.log10(np.sqrt((w ** 2).mean())), np.abs(w).max(),
               brms.max() / brms.min(), 20 * np.log10(brms.max() / brms.min())))
        log("    第 31 段频谱：0 Hz 处 %.1f dB；5 Hz 以上最大在 %.1f Hz，%.1f dB"
            % (20 * np.log10(r["spectrum"][0]), f[m][np.argmax(s_power[m])], 10 * np.log10(s_power[m].max())))
        log("    时频谱各段平均功率：5 Hz 以上最大在 %.1f Hz，%.1f dB"
            % (f[m][np.argmax(ta_power[m])], 10 * np.log10(ta_power[m].max())))
        log("    频带功率占比（不含 0 Hz）：" + "，".join(
            "%s 第31段 %.3f / 时频谱平均 %.3f" % (band_name(a, bb), fs_, ft_)
            for (a, bb), fs_, ft_ in zip(TF_BANDS, frac_s, frac_t)))
    log("  输出：" + os.path.relpath(fig1, PROJECT))
    log("  输出：" + os.path.relpath(csv1, PROJECT))
    log("")

    # ---- 机械臂平均
    avg = arm_average(groups)
    fig2 = os.path.join(OUT_DIR, "派生_机械臂_测试集_正常异常_平均谱与平均时频谱对比.png")
    sc2 = arm_average_figure(groups, avg, fig2)
    f = groups[0][0]["res"]["freq"]
    csv2 = os.path.join(OUT_DIR, "派生_机械臂_测试集_正常异常_第1段平均谱.csv")
    write_arm_avg_csv(avg, f, csv2)

    log("【机械臂测试集 平均】")
    for g in (0, 1):
        dom = {}
        for d in groups[g]:
            dom[d["domain"]] = dom.get(d["domain"], 0) + 1
        nb = set(d["res"]["n_blocks"] for d in groups[g])
        log("  标签 %d（%s）：%d 段，源域/目标域 %s，每段完整 8192 点段数 %s"
            % (g, "正常" if g == 0 else "异常", len(groups[g]), dom, sorted(nb)))
    log("  共用刻度：频谱纵轴 %.1f 到 %.1f dB；平均时频谱颜色 %.1f 到 %.1f dB"
        % (sc2["smax"] - SPEC_DB_RANGE, sc2["smax"] + 5, sc2["tmax"] - TF_DB_RANGE, sc2["tmax"]))
    _, dbn = band_fraction_db(f, avg[0]["spec_mean_amp"] ** 2, ARM_BANDS)
    _, dba = band_fraction_db(f, avg[1]["spec_mean_amp"] ** 2, ARM_BANDS)
    log("  第 1 段平均幅度谱，各频带功率 dB（平均幅度的平方和）：")
    for (a, bb), x, y in zip(ARM_BANDS, dbn, dba):
        log("    %-12s 正常 %.1f dB，异常 %.1f dB，异常减正常 %+.1f dB" % (band_name(a, bb), x, y, y - x))
    _, dbn = band_fraction_db(f, (avg[0]["tf_mean_amp"] ** 2).sum(axis=1), ARM_BANDS)
    _, dba = band_fraction_db(f, (avg[1]["tf_mean_amp"] ** 2).sum(axis=1), ARM_BANDS)
    log("  平均时频谱，各频带功率 dB：")
    for (a, bb), x, y in zip(ARM_BANDS, dbn, dba):
        log("    %-12s 正常 %.1f dB，异常 %.1f dB，异常减正常 %+.1f dB" % (band_name(a, bb), x, y, y - x))
    # 按域分开看，只作背景
    log("  按域分开（只作背景，不画进主对比图）：")
    for g in (0, 1):
        for dm in ("source", "target"):
            L = [d for d in groups[g] if d["domain"] == dm]
            TA = np.mean([(d["res"]["tf"] ** 2).mean(axis=1) for d in L], axis=0)
            _, db = band_fraction_db(f, TA, ARM_BANDS)
            log("    标签 %d %s %d 段，时频谱各段平均功率 频带 dB：%s"
                % (g, dm, len(L), "，".join("%s %.1f" % (band_name(a, bb), v) for (a, bb), v in zip(ARM_BANDS, db))))
    log("  输出：" + os.path.relpath(fig2, PROJECT))
    log("  输出：" + os.path.relpath(csv2, PROJECT))
    log("")

    # ---- 机械臂代表段
    by_file = {d["file"]: d for g in (0, 1) for d in groups[g]}
    reps = []
    for g in (0, 1):
        d = dict(by_file[ARM_SAMPLE[g]])
        d["pick"] = "%s，第 4 步样例" % ("正常" if g == 0 else "异常")
        reps.append(d)
    for dm, dmn in (("source", "源域"), ("target", "目标域")):
        for g in (0, 1):
            L = [d for d in groups[g] if d["domain"] == dm]
            p = dict(pick_median_level(L))
            p["pick"] = "%s%s，总功率居中" % (dmn, "正常" if g == 0 else "异常")
            p["pool"] = len(L)
            reps.append(p)
    fig3 = os.path.join(OUT_DIR, "派生_机械臂_测试集_正常异常_代表段对比.png")
    sc3 = arm_rep_figure(reps, fig3)
    log("【机械臂测试集 代表段】")
    log("  共用刻度：波形纵轴 ±%.3e；频谱纵轴 %.1f 到 %.1f dB；时频谱颜色 %.1f 到 %.1f dB"
        % (sc3["wmax"] * 1.05, sc3["smax"] - SPEC_DB_RANGE, sc3["smax"] + 5, sc3["tmax"] - TF_DB_RANGE, sc3["tmax"]))
    for d in reps:
        r = d["res"]
        w = r["wave"]
        log("  %s（%s）：属性 %s；总功率 %.2f dB；波形 RMS %.3e，绝对值最大 %.3e；频谱取%s"
            % (d["file"], d["pick"], d["attr"], d["level_db"], np.sqrt((w ** 2).mean()), np.abs(w).max(),
               r["spectrum_rule"]))
    log("  输出：" + os.path.relpath(fig3, PROJECT))
    log("")

    after = originals_md5(groups)
    changed = [k for k in before if before[k] != after[k]]
    log("原始数据 md5 核对：共 %d 项（三个压缩包、解开的干式变压器 10 个 wav、解开的机械臂测试集 200 个 wav）" % len(before))
    for k in list(before)[:3]:
        log("  %s：%s %s" % (k, after[k], "未变" if before[k] == after[k] else "变了"))
    log("  有变化的项数：%d" % len(changed))
    wavs = [p for p in os.listdir(OUT_DIR) if p.lower().endswith(".wav")]
    log("对比/输出/ 里的 wav 文件数：%d" % len(wavs))

    rec = os.path.join(OUT_DIR, "运行记录.txt")
    with open(rec, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
