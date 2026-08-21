#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
viral_mashup.py —— 抄爆款自动剪辑工作流

给一条参考视频（爆款视频）+ 一个素材库，本地自动完成：
  1. 拆解参考视频镜头结构（scenedetect 场景分割 + 关键帧 + whisper 转写台词）
  2. 从素材库按视觉相似度（颜色直方图 + 感知哈希）给每个镜头匹配画面，
     不硬凑、找不到就标记缺素材，交给人工后补
  3. 有人声台词的镜头自动配音（Edge-TTS），配音比原镜头长就把镜头拉长对齐
  4. 用 pyJianYingDraft 把最终结果拼成一份剪映草稿，直接在剪映里打开精修

思路来自 xilo2991（https://x.com/xilo2991/status/2073752063591473242）分享的
Codex 自动化剪辑工作流，这里做成不依赖 Codex 循环的本地一次性脚本。

全程不需要任何 AI/API key —— 镜头匹配用的是纯视觉特征（颜色/结构），不是语义匹配。

依赖：opencv-python、scenedetect、imagehash、pillow、mlx-whisper、edge-tts、pyJianYingDraft
（系统 ffmpeg/ffprobe）。遵循 project-conventions：用 .venv/bin/python 运行。

用法：
    .venv/bin/python viral_mashup/viral_mashup.py 参考视频.mp4
    .venv/bin/python viral_mashup/viral_mashup.py 参考视频.mp4 --asset-dir 我的素材库/
    .venv/bin/python viral_mashup/viral_mashup.py 参考视频.mp4 --project-name 带货示例
"""

import argparse
import asyncio
import collections
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

# ============================================================
# 1. 配置常量块
# ============================================================
HERE = Path(__file__).resolve().parent

ASSET_DIR_DEFAULT = HERE / "assets"
WORK_ROOT = HERE / "work"

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"

VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".flv", ".webm")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")

SCENE_THRESHOLD = 27.0     # scenedetect ContentDetector 阈值，沿用 star_clip.py 的经验值
MIN_SHOT_SEC = 0.5         # 短于这个的镜头并入相邻镜头，避免碎镜头

WHISPER_MODEL = "medium"
WHISPER_MLX_REPOS = {
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large": "mlx-community/whisper-large-v3-mlx",
}
MIN_VOICE_CHARS = 20       # 全片有效转写字符数低于这个，判定为「无人声」跳过配音

TTS_VOICE = "zh-CN-YunxiNeural"
TTS_RATE = "+0%"

FEATURE_SAMPLE_FRACS = (0.2, 0.5, 0.8)   # 视频素材抽帧位置（按时长比例）
MATCH_SCORE_THRESHOLD = 0.45             # 低于这个分数标记 missing，不硬凑
FALLBACK_SCORE = 0.6                     # 低于这个但高于阈值，标记为「降级匹配」供人工复核
DIVERSITY_WINDOW = 3                     # 同一素材不能在相邻 N 个镜头内重复出现（候选池耗尽除外）
HIST_WEIGHT = 0.5
PHASH_WEIGHT = 0.5
FEATURE_CACHE_NAME = ".feature_cache.json"

DRAFTS_ROOT = os.path.expanduser(
    "~/Movies/JianyingPro/User Data/Projects/com.lveditor.draft"
)
DRAFT_FPS = 30
KEN_BURNS_END_SCALE = 1.08   # 图片素材的缓慢推近幅度


# ============================================================
# 2. 工具函数
# ============================================================
def ensure_package(pkg, import_name=None):
    import importlib
    try:
        return importlib.import_module(import_name or pkg)
    except ImportError:
        print(f"  安装依赖 {pkg} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
        return importlib.import_module(import_name or pkg)


def run_cmd(cmd, **kw):
    res = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if res.returncode != 0:
        raise RuntimeError(f"命令失败: {' '.join(map(str, cmd))}\n{res.stderr[-2000:]}")
    return res.stdout


def ffprobe_duration(path):
    try:
        out = subprocess.run(
            [FFPROBE, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=30)
        return float(out.stdout.strip())
    except Exception:
        return 0.0


def ffprobe_resolution(path):
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", str(path)],
        capture_output=True, text=True, timeout=30)
    try:
        w, h = out.stdout.strip().split("x")
        return int(w), int(h)
    except Exception:
        return 1080, 1920


def iter_asset_files(asset_dir):
    for root, dirs, files in os.walk(asset_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if name.startswith("."):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in VIDEO_EXTS or ext in IMAGE_EXTS:
                yield os.path.join(root, name)


def _color_sig(frame_bgr, cv2):
    """HSV 颜色直方图签名，抄 star_clip.py 的 _color_sig。"""
    hsv = cv2.cvtColor(cv2.resize(frame_bgr, (160, 90)), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def compute_frame_features(frame_bgr):
    cv2 = ensure_package("opencv-python", "cv2")
    ih = ensure_package("imagehash")
    from PIL import Image
    hist = _color_sig(frame_bgr, cv2).tolist()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    phash = str(ih.phash(Image.fromarray(rgb)))
    return {"hist": hist, "phash": phash}


def hist_similarity(h1, h2, cv2):
    import numpy as np
    a = np.array(h1, dtype="float32")
    b = np.array(h2, dtype="float32")
    val = cv2.compareHist(a, b, cv2.HISTCMP_CORREL)
    return max(0.0, min(1.0, float(val)))


def phash_similarity(p1, p2, ih):
    h1 = ih.hex_to_hash(p1)
    h2 = ih.hex_to_hash(p2)
    dist = h1 - h2
    return max(0.0, 1.0 - dist / 64.0)


def combined_score(feat_a, feat_b, cv2, ih):
    hs = hist_similarity(feat_a["hist"], feat_b["hist"], cv2)
    ps = phash_similarity(feat_a["phash"], feat_b["phash"], ih)
    return float(HIST_WEIGHT * hs + PHASH_WEIGHT * ps)


def frame_at(cap, cv2, t_sec):
    cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
    ok, frame = cap.read()
    return frame if ok else None


# ============================================================
# 3. Step 1: 拆解参考视频
# ============================================================
def detect_scenes(video_path):
    try:
        from scenedetect import detect, ContentDetector
        scenes = detect(video_path, ContentDetector(threshold=SCENE_THRESHOLD))
        segs = [(s.get_seconds(), e.get_seconds()) for s, e in scenes]
        if segs:
            return segs
    except Exception as e:
        print(f"  [场景] 检测失败：{e}")
    dur = ffprobe_duration(video_path)
    return [(0.0, dur)] if dur > 0 else []


def merge_short_shots(scenes):
    if not scenes:
        return scenes
    merged = [list(scenes[0])]
    for s, e in scenes[1:]:
        if e - s < MIN_SHOT_SEC:
            merged[-1][1] = e  # 并入前一个镜头
        else:
            merged.append([s, e])
    # 首个镜头若过短，并入下一个
    if len(merged) > 1 and merged[0][1] - merged[0][0] < MIN_SHOT_SEC:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    return [(s, e) for s, e in merged]


def transcribe_reference(video_path, work_dir, model_size):
    """mlx-whisper 转写整段音轨，返回 [(start,end,text), ...]。遵循 project-conventions 用 mlx-whisper。"""
    cache = work_dir / "transcript.json"
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        print("  使用缓存的转录稿")
        return [SimpleNamespace(**seg) for seg in data]

    wav = work_dir / "_audio.wav"
    print("  抽取音轨 ...")
    run_cmd([FFMPEG, "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", str(wav)])

    ensure_package("mlx-whisper", "mlx_whisper")
    import mlx_whisper
    repo = WHISPER_MLX_REPOS.get(model_size, WHISPER_MLX_REPOS["medium"])
    print(f"  Whisper 转写中（{model_size}，MLX/GPU 加速）...")
    result = mlx_whisper.transcribe(str(wav), path_or_hf_repo=repo, language=None, verbose=False)
    segs = [{"start": seg["start"], "end": seg["end"], "text": seg["text"].strip()}
            for seg in result["segments"] if seg["text"].strip()]
    cache.write_text(json.dumps(segs, ensure_ascii=False, indent=1), encoding="utf-8")
    wav.unlink(missing_ok=True)
    print(f"  转写完成，共 {len(segs)} 句")
    return [SimpleNamespace(**seg) for seg in segs]


def assign_text_to_shots(shots, segments):
    """按时间重叠，把转写句子分配给重叠最多的镜头。"""
    for seg in segments:
        best_shot, best_overlap = None, 0.0
        for shot in shots:
            overlap = min(seg.end, shot["end"]) - max(seg.start, shot["start"])
            if overlap > best_overlap:
                best_overlap, best_shot = overlap, shot
        if best_shot is not None:
            best_shot["text"] = (best_shot["text"] + " " + seg.text).strip()


def split_reference(video_path, work_dir, whisper_model):
    """Step 1：拆镜头 + 抽关键帧 + 转写台词，输出 recipe.json。"""
    recipe_path = work_dir / "recipe.json"
    if recipe_path.exists():
        print("  recipe.json 已存在，跳过拆解（删除该文件可强制重跑）")
        return json.loads(recipe_path.read_text(encoding="utf-8"))

    cv2 = ensure_package("opencv-python", "cv2")
    keyframe_dir = work_dir / "keyframes"
    keyframe_dir.mkdir(exist_ok=True)

    print("  场景分割中 ...")
    scenes = merge_short_shots(detect_scenes(str(video_path)))
    if not scenes:
        raise RuntimeError("场景分割失败：参考视频拿不到任何镜头")
    print(f"  拆出 {len(scenes)} 个镜头")

    cap = cv2.VideoCapture(str(video_path))
    shots = []
    for i, (s, e) in enumerate(scenes, 1):
        mid = (s + e) / 2.0
        frame = frame_at(cap, cv2, mid)
        kf_path = keyframe_dir / f"shot_{i:03d}.jpg"
        if frame is not None:
            cv2.imwrite(str(kf_path), frame)
        shots.append({
            "shot_id": i, "start": round(s, 3), "end": round(e, 3),
            "duration": round(e - s, 3), "keyframe": str(kf_path), "text": "",
        })
    cap.release()

    print("  转写台词 ...")
    segments = transcribe_reference(video_path, work_dir, whisper_model)
    assign_text_to_shots(shots, segments)

    total_chars = sum(len(s["text"]) for s in shots)
    has_voiceover = total_chars >= MIN_VOICE_CHARS
    print(f"  台词共 {total_chars} 字 → {'有人声，将生成配音' if has_voiceover else '判定为无人声混剪，跳过配音'}")

    width, height = ffprobe_resolution(str(video_path))
    recipe = {
        "source": str(video_path), "width": width, "height": height,
        "has_voiceover": has_voiceover, "shots": shots,
    }
    recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, indent=1), encoding="utf-8")
    return recipe


# ============================================================
# 4. Step 2: 筛选和匹配素材
# ============================================================
def load_feature_cache(asset_dir):
    cache_path = Path(asset_dir) / FEATURE_CACHE_NAME
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_feature_cache(asset_dir, cache):
    cache_path = Path(asset_dir) / FEATURE_CACHE_NAME
    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def build_asset_index(asset_dir):
    """遍历素材库，按 mtime+size 缓存特征，返回 {asset_path: [feature, ...]}。"""
    cv2 = ensure_package("opencv-python", "cv2")
    cache = load_feature_cache(asset_dir)
    index = {}
    changed = False
    files = sorted(iter_asset_files(asset_dir))
    print(f"  素材库共 {len(files)} 个文件，建立视觉特征索引 ...")
    for path in files:
        st = os.stat(path)
        key = f"{os.path.relpath(path, asset_dir)}|{st.st_mtime_ns}|{st.st_size}"
        if key in cache:
            index[path] = cache[key]
            continue
        ext = os.path.splitext(path)[1].lower()
        feats = []
        try:
            if ext in IMAGE_EXTS:
                frame = cv2.imread(path)
                if frame is not None:
                    feats = [compute_frame_features(frame)]
            else:
                dur = ffprobe_duration(path)
                if dur <= 0:
                    continue
                cap = cv2.VideoCapture(path)
                for frac in FEATURE_SAMPLE_FRACS:
                    frame = frame_at(cap, cv2, dur * frac)
                    if frame is not None:
                        feats.append(compute_frame_features(frame))
                cap.release()
        except Exception as e:
            print(f"    跳过 {os.path.basename(path)}：{e}")
            continue
        if feats:
            cache[key] = feats
            index[path] = feats
            changed = True
    if changed:
        save_feature_cache(asset_dir, cache)
    return index


def select_asset_for_shot(shot_feat, asset_index, cv2, ih, recently_used):
    scored = []
    for path, feats in asset_index.items():
        score = max(combined_score(shot_feat, f, cv2, ih) for f in feats)
        scored.append((path, score))
    scored.sort(key=lambda x: -x[1])

    if not scored or scored[0][1] < MATCH_SCORE_THRESHOLD:
        return None, 0.0

    for path, score in scored:
        if score < MATCH_SCORE_THRESHOLD:
            break
        if path not in recently_used:
            return path, score
    # 候选池耗尽（都在多样性窗口内）：允许复用分数最高的那个
    return scored[0]


def match_assets(recipe, asset_dir, work_dir):
    """Step 2：给每个镜头匹配素材，输出 fragment_plan.json + matches.json，并复制素材到 matched/。"""
    matches_path = work_dir / "matches.json"
    if matches_path.exists():
        print("  matches.json 已存在，跳过匹配（删除该文件可强制重跑）")
        return json.loads(matches_path.read_text(encoding="utf-8"))

    cv2 = ensure_package("opencv-python", "cv2")
    ih = ensure_package("imagehash")

    asset_index = build_asset_index(asset_dir)
    if not asset_index:
        raise RuntimeError(f"素材库 {asset_dir} 里没有可用的图片/视频，先放几个素材进去")

    matched_dir = work_dir / "matched"
    matched_dir.mkdir(exist_ok=True)

    recently_used = collections.deque(maxlen=DIVERSITY_WINDOW)
    matches, fragment_plan = [], []
    missing_count = 0

    for shot in recipe["shots"]:
        kf_path = shot["keyframe"]
        frame = cv2.imread(kf_path) if os.path.exists(kf_path) else None
        shot_feat = compute_frame_features(frame) if frame is not None else None

        fragment_plan.append({
            "shot_id": shot["shot_id"], "duration": shot["duration"],
            "text": shot["text"], "keyframe": kf_path,
        })

        if shot_feat is None:
            matches.append({"shot_id": shot["shot_id"], "asset_path": None,
                             "score": 0.0, "status": "missing", "is_fallback": False})
            missing_count += 1
            continue

        asset_path, score = select_asset_for_shot(shot_feat, asset_index, cv2, ih, recently_used)
        if asset_path is None:
            matches.append({"shot_id": shot["shot_id"], "asset_path": None,
                             "score": 0.0, "status": "missing", "is_fallback": False})
            missing_count += 1
            continue

        ext = os.path.splitext(asset_path)[1].lower()
        dest = matched_dir / f"shot_{shot['shot_id']:03d}{ext}"
        shutil.copy2(asset_path, dest)  # 复制，不移动，不破坏原素材库
        recently_used.append(asset_path)
        matches.append({
            "shot_id": shot["shot_id"], "asset_path": str(dest),
            "source_asset": asset_path, "score": round(score, 3),
            "status": "ok", "is_fallback": score < FALLBACK_SCORE,
        })

    (work_dir / "fragment_plan.json").write_text(
        json.dumps(fragment_plan, ensure_ascii=False, indent=1), encoding="utf-8")
    matches_path.write_text(json.dumps(matches, ensure_ascii=False, indent=1), encoding="utf-8")

    fallback_count = sum(1 for m in matches if m.get("is_fallback"))
    print(f"  匹配完成：{len(matches) - missing_count} 个镜头有素材"
          f"（{fallback_count} 个是降级匹配，建议复核），{missing_count} 个缺素材待人工补")
    return matches


# ============================================================
# 5. Step 3: 生成配音
# ============================================================
async def _tts_async(text, mp3_path):
    edge_tts = ensure_package("edge-tts", "edge_tts")
    comm = edge_tts.Communicate(text, TTS_VOICE, rate=TTS_RATE)
    with open(mp3_path, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])


def generate_voiceover(recipe, matches, work_dir):
    """Step 3：按台词生成配音，配音更长就把镜头拉长；输出 timeline.json。"""
    timeline_path = work_dir / "timeline.json"
    if timeline_path.exists():
        print("  timeline.json 已存在，跳过配音（删除该文件可强制重跑）")
        return json.loads(timeline_path.read_text(encoding="utf-8"))

    match_by_shot = {m["shot_id"]: m for m in matches}
    voice_dir = work_dir / "voiceover"
    has_voiceover = recipe["has_voiceover"]
    if has_voiceover:
        voice_dir.mkdir(exist_ok=True)
        print("  Edge-TTS 配音中 ...")

    cum = 0.0
    timeline = []
    for shot in recipe["shots"]:
        duration = shot["duration"]
        audio_path, audio_dur = None, 0.0
        text = shot["text"].strip()

        if has_voiceover and text:
            mp3 = voice_dir / f"shot_{shot['shot_id']:03d}.mp3"
            for attempt in range(3):
                try:
                    asyncio.run(_tts_async(text, mp3))
                    break
                except Exception as e:
                    print(f"    镜头{shot['shot_id']} TTS 失败（第{attempt+1}次）：{e}")
            else:
                mp3 = None
            if mp3 is not None:
                audio_path = str(mp3)
                audio_dur = ffprobe_duration(mp3)
                duration = max(duration, audio_dur)

        m = match_by_shot.get(shot["shot_id"], {})
        timeline.append({
            "shot_id": shot["shot_id"], "start": round(cum, 3), "duration": round(duration, 3),
            "video_asset": m.get("asset_path"), "audio_path": audio_path,
            "audio_duration": round(audio_dur, 3), "text": text,
        })
        cum += duration

    timeline_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  配音/时间轴完成，成片预计 {cum:.1f} 秒")
    return timeline


# ============================================================
# 6. Step 4: 生成剪映草稿
# ============================================================
def extract_last_frame(video_path, dest_jpg):
    cv2 = ensure_package("opencv-python", "cv2")
    dur = ffprobe_duration(video_path)
    cap = cv2.VideoCapture(str(video_path))
    frame = frame_at(cap, cv2, max(0.0, dur - 0.08))
    cap.release()
    if frame is None:
        return False
    cv2.imwrite(str(dest_jpg), frame)
    return True


def build_draft(timeline, recipe, project_name, work_dir):
    """Step 4：用 pyJianYingDraft 拼出剪映草稿，写进剪映草稿目录。"""
    draft = ensure_package("pyJianYingDraft")
    from pyJianYingDraft import (DraftFolder, TrackSpec, TrackType, VideoSegment,
                                  AudioSegment, TextSegment, VideoMaterial, trange, Timerange,
                                  KeyframeProperty)

    if not os.path.exists(DRAFTS_ROOT):
        raise RuntimeError(f"没找到剪映草稿目录：{DRAFTS_ROOT}（先确认剪映专业版已安装并至少建过一个草稿）")

    folder = DraftFolder(DRAFTS_ROOT)
    width, height = recipe["width"], recipe["height"]
    script = folder.create_draft(project_name, width, height, fps=DRAFT_FPS, allow_replace=True)

    video_track = script.append_track(TrackSpec(TrackType.video))
    has_audio = any(t["audio_path"] for t in timeline)
    has_text = any(t["text"] for t in timeline)
    audio_track = script.append_track(TrackSpec(TrackType.audio)) if has_audio else None
    text_track = script.append_track(TrackSpec(TrackType.text)) if has_text else None

    freeze_dir = work_dir / "freeze_frames"
    missing_shots = []

    for shot in timeline:
        start, duration = shot["start"], shot["duration"]
        asset_path = shot["video_asset"]

        if asset_path is None:
            missing_shots.append(shot["shot_id"])
        else:
            ext = os.path.splitext(asset_path)[1].lower()
            if ext in IMAGE_EXTS:
                seg = VideoSegment(asset_path, trange(f"{start}s", f"{duration}s"))
                seg.add_keyframe(KeyframeProperty.uniform_scale, 0, 1.0)
                seg.add_keyframe(KeyframeProperty.uniform_scale, seg.target_timerange.duration,
                                  KEN_BURNS_END_SCALE)
                script.add_segment(seg, video_track)
            else:
                material = VideoMaterial(asset_path)
                target_us = int(round(duration * 1_000_000))
                if material.duration >= target_us:
                    src_start = max(0, (material.duration - target_us) // 2)
                    seg = VideoSegment(material, trange(f"{start}s", f"{duration}s"),
                                        source_timerange=Timerange(int(src_start), target_us))
                    script.add_segment(seg, video_track)
                else:
                    asset_sec = material.duration / 1_000_000
                    seg = VideoSegment(material, trange(f"{start}s", f"{asset_sec}s"))
                    script.add_segment(seg, video_track)
                    remain = duration - asset_sec
                    if remain > 0.05:
                        freeze_dir.mkdir(exist_ok=True)
                        freeze_jpg = freeze_dir / f"shot_{shot['shot_id']:03d}_freeze.jpg"
                        if extract_last_frame(asset_path, freeze_jpg):
                            seg2 = VideoSegment(str(freeze_jpg),
                                                 trange(f"{start + asset_sec}s", f"{remain}s"))
                            script.add_segment(seg2, video_track)

        if shot["audio_path"] and shot["audio_duration"] > 0:
            aseg = AudioSegment(shot["audio_path"], trange(f"{start}s", f"{shot['audio_duration']}s"))
            script.add_segment(aseg, audio_track)

        if shot["text"]:
            tseg = TextSegment(shot["text"], trange(f"{start}s", f"{duration}s"))
            script.add_segment(tseg, text_track)

    script.save()
    draft_dir = os.path.join(DRAFTS_ROOT, project_name)

    print(f"\n✓ 剪映草稿已生成：{draft_dir}")
    if missing_shots:
        print(f"  ⚠ {len(missing_shots)} 个镜头缺素材（镜头号：{missing_shots}），"
              f"这些镜头视频轨是空的，需要手动补")
    print("  打开剪映后请检查：")
    print("    1) 草稿能不能正常打开？")
    print("    2) 素材是不是都能正常显示？")
    print("    3) 时间轴对不对？每个镜头的时长和顺序是不是和预期一致？")
    print("    4) 字幕对不对？有没有遮挡关键内容？")
    print("    5) 配音和画面是不是同步？")
    return draft_dir


# ============================================================
# 7. 主流程
# ============================================================
def run(video_path, asset_dir=None, project_name=None, whisper_model=WHISPER_MODEL):
    video_path = Path(video_path).expanduser().resolve()
    if not video_path.exists():
        sys.exit(f"参考视频不存在：{video_path}")

    asset_dir = Path(asset_dir).expanduser().resolve() if asset_dir else ASSET_DIR_DEFAULT
    asset_dir.mkdir(parents=True, exist_ok=True)

    if not project_name:
        project_name = f"{datetime.now().strftime('%Y-%m-%d')}_{video_path.stem}"[:60]
    work_dir = WORK_ROOT / project_name
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] 拆解参考视频 → {work_dir/'recipe.json'}")
    recipe = split_reference(video_path, work_dir, whisper_model)

    print(f"[2/4] 匹配素材（素材库：{asset_dir}）")
    matches = match_assets(recipe, asset_dir, work_dir)

    print("[3/4] 生成配音 / 时间轴")
    timeline = generate_voiceover(recipe, matches, work_dir)

    print("[4/4] 生成剪映草稿")
    build_draft(timeline, recipe, project_name, work_dir)


# ============================================================
# 8. CLI 入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="抄爆款自动剪辑：参考视频 + 素材库 → 剪映草稿")
    parser.add_argument("video", nargs="?", help="参考视频路径")
    parser.add_argument("--asset-dir", help=f"素材库目录，默认 {ASSET_DIR_DEFAULT}")
    parser.add_argument("--project-name", help="草稿名称，默认 日期_参考视频文件名")
    parser.add_argument("--whisper-model", default=WHISPER_MODEL,
                         choices=list(WHISPER_MLX_REPOS), help="转写模型大小，默认 medium")
    args = parser.parse_args()

    video = args.video or input("参考视频路径：").strip().strip('"')
    run(video, asset_dir=args.asset_dir, project_name=args.project_name,
        whisper_model=args.whisper_model)
