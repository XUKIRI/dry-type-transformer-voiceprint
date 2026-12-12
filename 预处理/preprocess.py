#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
开关站干式变压器声纹识别：预处理步骤（第二阶段第 2 步）

能做的事：
  check   重新读清单里每一个 wav 的文件头，写出 预处理/格式核对.csv
  info    查看一个或几个 wav 的格式
  read    按需读取一个 wav（默认保留原采样率、保留全部通道、不切段），打印结果；
          只有加 --save 时才写出派生 wav，且只能写到 预处理/输出/

不做的事：不降噪，不做频谱或特征，不做正常异常对比。不改原始录音和压缩包。

只用 Python 标准库（wave、array、csv），不需要 numpy、soundfile、ffmpeg。
"""

import argparse
import array
import csv
import hashlib
import os
import re
import struct
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
PUBLIC = os.path.join(PROJECT, "公开数据")
MANIFEST = os.path.join(PUBLIC, "整理清单.csv")
OUT_DIR = os.path.join(HERE, "输出")

FORMAT_NAMES = {
    0x0001: "PCM（整数，未压缩）",
    0x0003: "IEEE 浮点",
    0x0006: "A-law",
    0x0007: "mu-law",
    0xFFFE: "WAVE_FORMAT_EXTENSIBLE",
}

# 旧记录（计划原文）：变压器 64 通道阵列，48 kHz、16 位、约 10 秒；机械臂单通道，16 kHz、16 位、约 7.9 秒
OLD_RECORD = {
    "干式变压器": {"阵列通道数": 64, "采样率_Hz": 48000, "位深": 16, "时长_秒": 10.0},
    "机械臂": {"阵列通道数": 1, "采样率_Hz": 16000, "位深": 16, "时长_秒": 7.9},
}


# ---------------------------------------------------------------- 文件头

def read_riff_header(path):
    """直接解析 RIFF 块，得到格式码、通道数、采样率、位深、块对齐、data 字节数和块列表。"""
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise ValueError("不是 RIFF/WAVE 文件：%s" % path)
        riff_size = struct.unpack("<I", head[4:8])[0]
        chunks = []
        fmt = None
        data_bytes = None
        while True:
            h = f.read(8)
            if len(h) < 8:
                break
            cid = h[:4].decode("latin1")
            csize = struct.unpack("<I", h[4:8])[0]
            chunks.append("%s(%d)" % (cid.strip(), csize))
            if cid == "fmt ":
                body = f.read(csize)
                code, nch, sr, byte_rate, block_align, bits = struct.unpack("<HHIIHH", body[:16])
                fmt = dict(格式码=code, 通道数=nch, 采样率_Hz=sr, 字节率=byte_rate,
                           块对齐=block_align, 位深=bits, fmt块长度=csize)
                if csize & 1:
                    f.read(1)
            elif cid == "data":
                data_bytes = csize
                break  # data 之后的块不影响格式，不再读
            else:
                f.seek(csize + (csize & 1), 1)
    if fmt is None or data_bytes is None:
        raise ValueError("缺少 fmt 或 data 块：%s" % path)
    fmt["data字节数"] = data_bytes
    fmt["RIFF声明长度"] = riff_size
    fmt["块列表"] = " ".join(chunks)
    fmt["编码"] = FORMAT_NAMES.get(fmt["格式码"], "未知格式码 0x%04X" % fmt["格式码"])
    return fmt


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------- 阵列文件配对

PAIR_RE = re.compile(r"record CH(\d+)~CH(\d+)\.wav$")


def array_part(path):
    """干式变压器文件名里的通道范围，例如 'CH1~CH32'。不是这种文件名就返回空。"""
    m = PAIR_RE.search(os.path.basename(path))
    if not m:
        return ""
    return "CH%s~CH%s" % (m.group(1), m.group(2))


def pair_path(path):
    """同一目录下另一半通道的文件。没有就返回 None。"""
    d = os.path.dirname(path)
    base = os.path.basename(path)
    if base == "record CH1~CH32.wav":
        other = os.path.join(d, "record CH33~CH64.wav")
    elif base == "record CH33~CH64.wav":
        other = os.path.join(d, "record CH1~CH32.wav")
    else:
        return None
    return other if os.path.exists(other) else None


# ---------------------------------------------------------------- 清单

def load_manifest():
    with open(MANIFEST, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def manifest_lookup(path):
    """按绝对路径在清单里找这一行。"""
    ap = os.path.abspath(path)
    for r in load_manifest():
        if os.path.abspath(os.path.join(PUBLIC, r["文件"])) == ap:
            return r
    return None


# ---------------------------------------------------------------- 读取音频

class Audio(object):
    """读出来的声音。channels 是每个通道一个 array('h')（16 位整数），编号从 1 开始记在 channel_ids 里。"""

    def __init__(self, path, sample_rate, bits, channels, channel_ids, start_s,
                 orig_frames, orig_sample_rate, notes):
        self.path = path
        self.sample_rate = sample_rate
        self.bits = bits
        self.channels = channels
        self.channel_ids = channel_ids
        self.start_s = start_s
        self.orig_frames = orig_frames
        self.orig_sample_rate = orig_sample_rate
        self.notes = notes

    @property
    def n_channels(self):
        return len(self.channels)

    @property
    def n_frames(self):
        return len(self.channels[0]) if self.channels else 0

    @property
    def duration_s(self):
        return self.n_frames / float(self.sample_rate) if self.sample_rate else 0.0


def _read_pcm16(path):
    """用标准库 wave 读出 16 位 PCM，返回 (交错的 array('h'), 通道数, 采样率, 帧数)。"""
    with wave.open(path, "rb") as w:
        if w.getcomptype() != "NONE":
            raise ValueError("不是未压缩 PCM：%s（%s）" % (path, w.getcompname()))
        if w.getsampwidth() != 2:
            raise ValueError("位深不是 16 位：%s（%d 字节）" % (path, w.getsampwidth()))
        nch = w.getnchannels()
        sr = w.getframerate()
        nf = w.getnframes()
        raw = w.readframes(nf)
    a = array.array("h")
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    if len(a) != nf * nch:
        raise ValueError("数据长度和帧数不符：%s" % path)
    return a, nch, sr, nf


def parse_channels(spec, total):
    """把 '3'、'1,5,9'、'1-4'、'1-4,10' 解析成 1 开始的通道编号列表。None 或 'all' 表示全部。"""
    if spec is None or str(spec).strip().lower() in ("", "all", "全部"):
        return list(range(1, total + 1))
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a), int(b)
            if a > b:
                raise ValueError("通道范围写反了：%s" % part)
            rng = range(a, b + 1)
        else:
            rng = [int(part)]
        for c in rng:
            if c < 1 or c > total:
                raise ValueError("通道 %d 超出范围，这个文件（或合并后）共 %d 个通道" % (c, total))
            if c not in out:
                out.append(c)
    if not out:
        raise ValueError("没有选出任何通道")
    return out


def load(path, channels=None, start=None, end=None, resample_to=None, join_pair=False):
    """
    按需读取一个 wav。
      channels     None 表示全部通道；也可以给 '3'、'1,5'、'1-4' 这样的字符串，或编号列表。
      start, end   切段的起止时间（秒）。None 表示从头 / 到尾。起点包含，终点不包含。
      resample_to  None 表示不重采样，保留原采样率。给了数值才重采样。
      join_pair    False（默认）：只读指定的这一个文件，保留这个文件里的全部通道。
                   True：把干式变压器同一目录下的 CH1~CH32 和 CH33~CH64 两个文件
                   按通道拼成 64 通道。通道编号按文件名：CH1~CH32 是 1–32，
                   CH33~CH64 是 33–64。没有另一半时报错。
    返回 Audio。
    """
    notes = []
    a, nch, sr, nf = _read_pcm16(path)
    parts = [(path, a, nch)]

    joined = False
    if join_pair:
        other = pair_path(path)
        if other is None:
            raise ValueError("这个文件没有可合并的另一半通道：%s" % path)
        b, nch2, sr2, nf2 = _read_pcm16(other)
        if sr2 != sr or nf2 != nf:
            raise ValueError("两个文件的采样率或帧数不同，不能合并：%s / %s" % (path, other))
        if os.path.basename(path) == "record CH33~CH64.wav":
            parts = [(other, b, nch2), (path, a, nch)]
        else:
            parts = [(path, a, nch), (other, b, nch2)]
        joined = True
    elif pair_path(path) is not None:
        notes.append("只读了 %s 这一个文件。通道 1–32 是这个文件内部的编号，对应文件名里的 %s"
                     % (os.path.basename(path), array_part(path)))

    total = sum(p[2] for p in parts)
    if joined:
        notes.append("已合并同一目录的 %s 和 %s，按通道拼成 %d 通道"
                     % (os.path.basename(parts[0][0]), os.path.basename(parts[1][0]), total))
    if isinstance(channels, (list, tuple)):
        sel = parse_channels(",".join(str(c) for c in channels), total)
    else:
        sel = parse_channels(channels, total)

    # 全局通道编号 -> (第几个文件, 文件内 0 开始的通道)
    offset = []
    k = 0
    for idx, p in enumerate(parts):
        offset.append((k + 1, k + p[2], idx))
        k += p[2]

    def locate(g):
        for lo, hi, idx in offset:
            if lo <= g <= hi:
                return idx, g - lo
        raise ValueError(g)

    # 切段
    s0 = 0 if start is None else int(round(start * sr))
    s1 = nf if end is None else int(round(end * sr))
    if s0 < 0 or (start is not None and start < 0):
        raise ValueError("起始时间不能小于 0")
    if s0 > nf:
        raise ValueError("起始时间 %.6f 秒超过了整段时长 %.6f 秒" % (start, nf / float(sr)))
    if s1 > nf:
        notes.append("结束时间 %.6f 秒超过整段时长 %.6f 秒，按整段结尾截" % (end, nf / float(sr)))
        s1 = nf
    if s1 <= s0:
        raise ValueError("结束时间必须晚于起始时间")
    if start is not None or end is not None:
        notes.append("切段：第 %d 到第 %d 个采样点（不含终点）" % (s0, s1))

    chans = []
    for g in sel:
        idx, c = locate(g)
        _, data, pnc = parts[idx]
        ch = data[c::pnc]
        chans.append(ch[s0:s1])

    out_sr = sr
    if resample_to is not None:
        if resample_to <= 0:
            raise ValueError("目标采样率必须大于 0")
        if resample_to != sr:
            chans = [_resample_linear(ch, sr, resample_to) for ch in chans]
            notes.append("已重采样：%d Hz -> %d Hz（线性插值，只在显式指定时执行）" % (sr, resample_to))
            out_sr = resample_to

    return Audio(path=path, sample_rate=out_sr, bits=16, channels=chans, channel_ids=sel,
                 start_s=s0 / float(sr), orig_frames=nf, orig_sample_rate=sr, notes=notes)


def _resample_linear(ch, sr_in, sr_out):
    """线性插值重采样。只在显式给了 --resample 时调用。"""
    n_in = len(ch)
    n_out = int(round(n_in * sr_out / float(sr_in)))
    out = array.array("h", bytes(2 * n_out))
    ratio = sr_in / float(sr_out)
    for i in range(n_out):
        x = i * ratio
        j = int(x)
        if j >= n_in - 1:
            out[i] = ch[n_in - 1]
            continue
        frac = x - j
        v = ch[j] * (1 - frac) + ch[j + 1] * frac
        out[i] = int(round(v))
    return out


def save_derived(audio, name):
    """把读出来的结果写成派生 wav，只能写到 预处理/输出/。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    name = os.path.basename(name)
    if not name.lower().endswith(".wav"):
        name += ".wav"
    dst = os.path.join(OUT_DIR, name)
    nch = audio.n_channels
    inter = array.array("h", bytes(2 * nch * audio.n_frames))
    for c, ch in enumerate(audio.channels):
        inter[c::nch] = ch
    if sys.byteorder != "little":
        inter.byteswap()
    with wave.open(dst, "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(2)
        w.setframerate(audio.sample_rate)
        w.writeframes(inter.tobytes())
    return dst


# ---------------------------------------------------------------- 格式核对

def fmt_seconds(x):
    return "%.6f" % x


def check(out_csv):
    rows = load_manifest()
    out = []
    for r in rows:
        p = os.path.join(PUBLIC, r["文件"])
        h = read_riff_header(p)
        with wave.open(p, "rb") as w:
            nf = w.getnframes()
            comp = w.getcomptype()
        dur = nf / float(h["采样率_Hz"])
        dev = r["设备"]
        part = array_part(p)
        other = pair_path(p)
        if part:
            arr = "本文件 32 通道，与同目录另一半合起来是 64 通道" if h["通道数"] == 32 else "本文件 %d 通道" % h["通道数"]
        else:
            arr = "单通道" if h["通道数"] == 1 else "%d 通道" % h["通道数"]

        m_ch, m_sr, m_bits, m_dur = r["通道数"], r["采样率_Hz"], r["位深"], r["时长_秒"]
        same = (str(h["通道数"]) == m_ch and str(h["采样率_Hz"]) == m_sr and str(h["位深"]) == m_bits)
        dur_diff = dur - float(m_dur)
        if same and abs(dur_diff) < 0.005 + 1e-9:
            vs_manifest = "一致（时长是清单四舍五入到两位小数）" if abs(dur_diff) > 1e-9 else "一致"
        else:
            vs_manifest = "不一致"

        old = OLD_RECORD.get(dev, {})
        old_sr_ok = old.get("采样率_Hz") == h["采样率_Hz"]
        old_bits_ok = old.get("位深") == h["位深"]
        old_dur_ok = abs(old.get("时长_秒", -1) - dur) < 0.05
        if part:
            ch_note = "旧记录说 64 通道阵列：指两个 32 通道文件合起来，单个文件是 %d 通道" % h["通道数"]
        else:
            ch_note = "单通道，与旧记录一致" if old.get("阵列通道数") == h["通道数"] else "通道数与旧记录不同"
        vs_old = ch_note + "；" + "、".join([
            "采样率一致" if old_sr_ok else "采样率不同",
            "位深一致" if old_bits_ok else "位深不同",
            "时长一致（约 %.1f 秒）" % old.get("时长_秒", 0) if old_dur_ok else "时长不同",
        ])

        md5_now = md5_of(p)
        out.append({
            "设备": dev,
            "工况": r["工况"],
            "归类": r["归类"],
            "是否重复": r["是否重复"],
            "文件": r["文件"],
            "阵列部分": part if part else "单通道",
            "配对文件": os.path.relpath(other, PUBLIC) if other else "",
            "格式码": "0x%04X" % h["格式码"],
            "编码": h["编码"],
            "文件内通道数": h["通道数"],
            "采样率_Hz": h["采样率_Hz"],
            "位深": h["位深"],
            "块对齐_字节": h["块对齐"],
            "字节率": h["字节率"],
            "帧数": nf,
            "时长_秒": fmt_seconds(dur),
            "data字节数": h["data字节数"],
            "RIFF块": h["块列表"],
            "wave模块压缩类型": comp,
            "阵列说明": arr,
            "清单_通道数": m_ch,
            "清单_采样率_Hz": m_sr,
            "清单_位深": m_bits,
            "清单_时长_秒": m_dur,
            "与清单对比": vs_manifest,
            "与旧记录对比": vs_old,
            "md5_本次": md5_now,
            "md5与清单一致": "是" if md5_now == r["md5"] else "否",
        })

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    return out


def summarize_check(out):
    import collections
    groups = collections.OrderedDict()
    for o in out:
        key = (o["设备"], o["工况"], o["归类"], o["是否重复"] if o["是否重复"] != "否" else "否")
        groups.setdefault(key, []).append(o)
    lines = []
    for key, lst in groups.items():
        fmts = collections.Counter((x["文件内通道数"], x["采样率_Hz"], x["位深"], x["编码"], x["帧数"], x["时长_秒"]) for x in lst)
        for f, n in fmts.items():
            lines.append("%s | %s | %s | 重复:%s | %d 个文件 | 文件内 %s 通道 | %s Hz | %s 位 | %s | %s 帧 | %s 秒"
                         % (key[0], key[1], key[2], key[3], n, f[0], f[1], f[2], f[3], f[4], f[5]))
    return lines



# ---------------------------------------------------------------- 验证

def _pick(rows, dev, cond, dup=False):
    for r in rows:
        is_dup = r["是否重复"] != "否"
        if r["设备"] == dev and r["工况"] == cond and is_dup == dup:
            return r
    raise KeyError((dev, cond, dup))


def verify(out_txt):
    """对每一类至少读一遍，核对通道数、采样率，并检查选通道、切段、合并、重采样、写出派生文件。"""
    import datetime
    rows = load_manifest()
    lines = []
    fails = []

    def log(msg=""):
        lines.append(msg)

    def expect(cond, msg):
        if not cond:
            fails.append(msg)
            log("  不通过：" + msg)

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    log("预处理验证结果")
    log("时间：%s（北京时间）" % now)
    log("")
    log("一、每一类读一遍（默认：保留原采样率、保留这个文件的全部通道、不切段）")
    log("")
    cats = [
        ("干式变压器", "额定负载", False),
        ("干式变压器", "风机正常", False),
        ("干式变压器", "风机异物侵入", False),
        ("干式变压器", "螺丝松动", False),
        ("干式变压器", "局部放电", False),
        ("干式变压器", "螺丝松动", True),
        ("机械臂", "正常运行", False),
        ("机械臂", "测试集，正常", False),
        ("机械臂", "测试集，异常", False),
    ]
    for dev, cond, dup in cats:
        sub = [r for r in rows if r["设备"] == dev and r["工况"] == cond and (r["是否重复"] != "否") == dup]
        results = set()
        for r in sub:
            p = os.path.join(PUBLIC, r["文件"])
            h = read_riff_header(p)
            a = load(p)
            ok = (a.n_channels == h["通道数"] and a.sample_rate == h["采样率_Hz"]
                  and a.n_frames == a.orig_frames and a.bits == h["位深"])
            if not ok:
                fails.append("读出结果与文件头不符：" + r["文件"])
            results.add((h["通道数"], h["采样率_Hz"], h["位深"], h["编码"], a.n_channels, a.sample_rate,
                         a.n_frames, "%.6f" % a.duration_s, ok))
        tag = "，重复不另计" if dup else ""
        for x in sorted(results):
            log("- %s，%s（%s%s）：%d 个文件" % (dev, cond, sub[0]["归类"], tag, len(sub)))
            log("  文件头：%d 通道，%d Hz，%d 位，%s" % (x[0], x[1], x[2], x[3]))
            log("  默认读出：%d 个通道，%d Hz，%d 帧，%s 秒。%s" % (x[4], x[5], x[6], x[7], "对得上" if x[8] else "对不上"))
    log("")

    log("二、选项检查（用干式变压器局部放电的两个文件和机械臂测试集一段异常）")
    log("")
    base = os.path.join(PUBLIC, "解开/干式变压器/Localization of Mechanical and Electrical Defects in Dry-Type Transformers Using an Optimized Acoustic Imaging Approach/Section2_signal_data_and_analysis_code")
    pd_lo = os.path.join(base, "PD/record CH1~CH32.wav")
    pd_hi = os.path.join(base, "PD/record CH33~CH64.wav")
    rob = os.path.join(PUBLIC, _pick(rows, "机械臂", "测试集，异常")["文件"])

    lo = load(pd_lo)
    hi = load(pd_hi)

    # 选通道
    s = load(pd_lo, channels="3,7-9")
    ok = s.channel_ids == [3, 7, 8, 9] and all(s.channels[k] == lo.channels[i - 1] for k, i in enumerate(s.channel_ids))
    expect(ok, "选通道 3,7-9")
    log("- 选通道 --channels 3,7-9（局部放电 CH1~CH32）：读出 %d 个通道，编号 %s，内容与原文件对应通道逐点相同：%s"
        % (s.n_channels, ",".join(map(str, s.channel_ids)), "是" if ok else "否"))

    # 切段
    c = load(pd_lo, start=2.0, end=3.5)
    ok = c.n_frames == 72000 and all(c.channels[k] == lo.channels[k][96000:168000] for k in range(32))
    expect(ok, "切段 2.0–3.5 秒")
    log("- 切段 --start 2 --end 3.5（局部放电 CH1~CH32）：读出 %d 帧，%.6f 秒，是原文件第 96000 到 168000 个采样点：%s"
        % (c.n_frames, c.duration_s, "是" if ok else "否"))

    # 合并两半
    j1 = load(pd_lo, join_pair=True)
    j2 = load(pd_hi, join_pair=True)
    ok = (j1.n_channels == 64 and j2.n_channels == 64
          and all(j1.channels[k] == lo.channels[k] for k in range(32))
          and all(j1.channels[32 + k] == hi.channels[k] for k in range(32))
          and all(j1.channels[k] == j2.channels[k] for k in range(64)))
    expect(ok, "合并 64 通道")
    log("- 合并 --join-pair（局部放电）：读出 %d 个通道。通道 1–32 与 CH1~CH32 文件相同，通道 33–64 与 CH33~CH64 文件相同，从两个文件分别出发合并结果相同：%s"
        % (j1.n_channels, "是" if ok else "否"))

    # 重采样默认关闭
    d = load(rob)
    ok = d.sample_rate == 16000
    expect(ok, "默认不重采样")
    rs = load(rob, resample_to=8000)
    ok2 = rs.sample_rate == 8000 and abs(rs.n_frames - d.n_frames / 2) <= 1
    expect(ok2, "显式重采样")
    log("- 重采样（机械臂测试，异常）：默认 %d Hz，不重采样：%s。加 --resample 8000 后 %d Hz，%d 帧：%s"
        % (d.sample_rate, "是" if ok else "否", rs.sample_rate, rs.n_frames, "是" if ok2 else "否"))

    # 错误输入
    errs = []
    for kw, p in ((dict(channels="2"), rob), (dict(join_pair=True), rob), (dict(start=5, end=4), pd_lo)):
        try:
            load(p, **kw)
            errs.append(False)
        except ValueError:
            errs.append(True)
    expect(all(errs), "错误输入应报错")
    log("- 错误输入：单通道文件选通道 2、机械臂文件要求合并、结束时间早于起始时间，三种都报错并退出：%s"
        % ("是" if all(errs) else "否"))
    log("")

    log("三、派生文件")
    log("")
    clip = load(pd_lo, start=0.0, end=0.2)
    dst = save_derived(clip, "验证样例_局部放电_CH1~CH32_前0.2秒.wav")
    h = read_riff_header(dst)
    back = load(dst, join_pair=False)
    ok = (h["通道数"] == 32 and h["采样率_Hz"] == 48000 and back.n_frames == 9600
          and all(back.channels[k] == lo.channels[k][:9600] for k in range(32)))
    expect(ok, "派生文件内容")
    log("- 写出 %s：%d 通道，%d Hz，%d 帧，%.6f 秒，%d 字节。读回来与原文件前 0.2 秒逐点相同：%s"
        % (os.path.relpath(dst, PROJECT), h["通道数"], h["采样率_Hz"], back.n_frames, back.duration_s,
           os.path.getsize(dst), "是" if ok else "否"))
    log("  这是派生文件，只用来验证写出功能，不作为数据使用。")
    log("")

    log("四、原始文件没有改动")
    log("")
    bad_md5 = [r["文件"] for r in rows if md5_of(os.path.join(PUBLIC, r["文件"])) != r["md5"]]
    expect(not bad_md5, "解开的 wav 与清单 md5 不一致")
    log("- 解开的 %d 个 wav，md5 与整理清单逐个一致：%s" % (len(rows), "是" if not bad_md5 else "否"))
    archives = [
        (os.path.join(PROJECT, "干式变压器异常声纹公开参考数据_Zhang2023_Zenodo10012005.rar"), "5eda5b321084718b9c7561ac37af923d"),
        (os.path.join(PUBLIC, "机械臂_DCASE2024_RoboticArm_train.zip"), "41e66e7ef988c2d5b722a62eca93a487"),
        (os.path.join(PUBLIC, "机械臂_DCASE2024_RoboticArm_test.zip"), "ba36d4cbb22a6d8ff080df92bad4a72e"),
    ]
    for p, m in archives:
        got = md5_of(p)
        expect(got == m, "压缩包 md5 变了：" + p)
        log("- %s：md5 %s，与之前记录%s" % (os.path.relpath(p, PROJECT), got, "一致" if got == m else "不一致"))
    log("")
    log("结论：%s" % ("全部通过。" if not fails else "有不通过项：" + "；".join(fails)))

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return lines, fails


# ---------------------------------------------------------------- 命令行

def describe(audio, label=None):
    lines = []
    if label:
        lines.append(label)
    lines.append("文件：%s" % audio.path)
    lines.append("原文件：%d 通道，%d Hz，%d 位，%d 帧，%.6f 秒"
                 % (_read_pcm16_nch(audio.path), audio.orig_sample_rate, audio.bits,
                    audio.orig_frames, audio.orig_frames / float(audio.orig_sample_rate)))
    ids = audio.channel_ids
    if len(ids) == 1:
        ch_txt = "通道 %d" % ids[0]
    elif ids == list(range(ids[0], ids[-1] + 1)):
        ch_txt = "通道 %d–%d" % (ids[0], ids[-1])
    else:
        ch_txt = "通道 " + ",".join(str(i) for i in ids)
    lines.append("读出：%d 个通道（%s），%d Hz，%d 帧，%.6f 秒，从原文件 %.6f 秒处开始"
                 % (audio.n_channels, ch_txt, audio.sample_rate, audio.n_frames, audio.duration_s, audio.start_s))
    for n in audio.notes:
        lines.append("说明：" + n)
    return "\n".join(lines)


def _read_pcm16_nch(path):
    return read_riff_header(path)["通道数"]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="预处理步骤：读 wav 文件头、按需读取（选通道、切段、可选重采样）。默认保留原采样率、保留全部通道、不切段。")
    sub = ap.add_subparsers(dest="cmd")

    c = sub.add_parser("check", help="重新读清单里所有 wav 的文件头，写出格式核对表")
    c.add_argument("--out", default=os.path.join(HERE, "格式核对.csv"))

    i = sub.add_parser("info", help="查看一个或几个 wav 的格式，并带上清单里的归类")
    i.add_argument("files", nargs="+")

    r = sub.add_parser("read", help="按需读取一个 wav")
    r.add_argument("file")
    r.add_argument("--channels", default=None,
                   help="选通道，编号从 1 开始。例如 3、1,5,9、1-4。默认全部通道")
    r.add_argument("--start", type=float, default=None, help="切段起点（秒），默认从头")
    r.add_argument("--end", type=float, default=None, help="切段终点（秒），默认到尾")
    r.add_argument("--resample", type=int, default=None,
                   help="重采样到指定采样率。默认不重采样，保留原采样率")
    r.add_argument("--join-pair", action="store_true",
                   help="干式变压器：把同一目录的 CH1~CH32 和 CH33~CH64 合并成 64 通道。默认不合并，只读指定的文件")
    r.add_argument("--save", default=None,
                   help="把结果写成派生 wav，文件名。只写到 预处理/输出/。默认不写")

    v = sub.add_parser("verify", help="对每一类读一遍并检查各选项，写出验证结果")
    v.add_argument("--out", default=os.path.join(HERE, "验证结果.txt"))

    args = ap.parse_args(argv)

    if args.cmd == "verify":
        lines, fails = verify(args.out)
        print("\n".join(lines))
        return 0 if not fails else 3

    if args.cmd == "check":
        out = check(args.out)
        print("共核对 %d 个 wav，写出 %s" % (len(out), args.out))
        for line in summarize_check(out):
            print(line)
        return 0

    if args.cmd == "info":
        for p in args.files:
            h = read_riff_header(p)
            with wave.open(p, "rb") as w:
                nf = w.getnframes()
            m = manifest_lookup(p)
            print("文件：%s" % p)
            print("  格式码 0x%04X，%s；%d 通道；%d Hz；%d 位；%d 帧；%.6f 秒"
                  % (h["格式码"], h["编码"], h["通道数"], h["采样率_Hz"], h["位深"], nf, nf / float(h["采样率_Hz"])))
            if m:
                print("  清单：设备 %s，工况 %s，归类 %s，是否重复 %s" % (m["设备"], m["工况"], m["归类"], m["是否重复"]))
            part = array_part(p)
            if part:
                print("  阵列部分：%s（与同目录另一半合起来是 64 通道）" % part)
        return 0

    if args.cmd == "read":
        audio = load(args.file, channels=args.channels, start=args.start, end=args.end,
                     resample_to=args.resample, join_pair=args.join_pair)
        m = manifest_lookup(args.file)
        label = None
        if m:
            label = "清单：设备 %s，工况 %s，归类 %s，是否重复 %s" % (m["设备"], m["工况"], m["归类"], m["是否重复"])
        print(describe(audio, label))
        if args.save:
            dst = save_derived(audio, args.save)
            print("已写出派生文件：%s" % dst)
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, wave.Error, OSError) as e:
        print("出错：%s" % e, file=sys.stderr)
        sys.exit(2)
