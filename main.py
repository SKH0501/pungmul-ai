from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import librosa
import numpy as np
import tempfile
import os
import json
import subprocess
import imageio_ffmpeg

app = FastAPI()

# CORS 설정 (React에서 호출 가능하게)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "https://pungmul-frontend.vercel.app"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "풍물 AI 분석 서버 실행 중! (소단락 기반)"}


# gold_labels.json 로드 (main.py와 같은 폴더 기준)
GOLD_LABELS_PATH = os.path.join(os.path.dirname(__file__), "gold_labels.json")

with open(GOLD_LABELS_PATH, "r", encoding="utf-8") as f:
    GOLD_LABELS = json.load(f)


def to_seconds(t):
    """'01:30' -> 90 (초). 이미 숫자면 그대로 반환."""
    if isinstance(t, (int, float)):
        return float(t)
    m, s = t.split(":")
    return int(m) * 60 + int(s)


def analyze_segment(hit_times, seg):
    """
    하나의 소단락(segment)에 대해 박자 분석.
    hit_times: 전체 오디오에서 검출된 타격 시점(초) 리스트
    seg: {"name", "start", "end", "hit_count"}
    """
    start = to_seconds(seg["start"])
    end = to_seconds(seg["end"])
    expected_hits = seg["hit_count"]
    duration = end - start

    # 이 구간에 속하는 타격만 추출
    seg_hits = [h for h in hit_times if start <= h < end]
    detected_hits = len(seg_hits)

    # "마지막"처럼 타격 1회짜리 구간 — 박자 비교 의미 없음, 타격 유무만 체크
    if expected_hits <= 1:
        return {
            "name": seg["name"],
            "start": seg["start"],
            "end": seg["end"],
            "expected_hits": expected_hits,
            "detected_hits": detected_hits,
            "hit_detected": detected_hits >= 1,
            "expected_bpm": None,
            "detected_bpm": None,
            "hit_count_error_ratio": None,
            "feedback": "타격 감지됨" if detected_hits >= 1 else "타격이 감지되지 않았어요"
        }

    expected_bpm = round(expected_hits / duration * 60, 1)
    detected_bpm = round(detected_hits / duration * 60, 1) if duration > 0 else 0

    # 타격 수 오차율 (기준 대비 얼마나 다른지)
    hit_count_error_ratio = round(abs(detected_hits - expected_hits) / expected_hits, 3)

    # 구간 내 타격 간격의 표준편차로 "흔들림" 측정 (간격이 일정할수록 안정적)
    intervals = np.diff(seg_hits) if len(seg_hits) >= 2 else []
    stability = round(float(np.std(intervals)), 3) if len(intervals) > 0 else None

    # 피드백 생성
    if hit_count_error_ratio < 0.1:
        feedback = "박자가 정확해요 🎉"
    elif hit_count_error_ratio < 0.25:
        feedback = "박자가 약간 흔들렸어요 💪"
    else:
        feedback = "박자 차이가 커요. 다시 연습해봐요 🎵"

    return {
        "name": seg["name"],
        "start": seg["start"],
        "end": seg["end"],
        "expected_hits": expected_hits,
        "detected_hits": detected_hits,
        "hit_count_error_ratio": hit_count_error_ratio,
        "expected_bpm": expected_bpm,
        "detected_bpm": detected_bpm,
        "stability_std": stability,
        "feedback": feedback
    }


def get_segments_by_garak_name(garak_name: str):
    """gold_labels.json에서 가락 이름으로 segments 리스트 찾기"""
    for garak in GOLD_LABELS["garaks"]:
        if garak["name"] == garak_name:
            return garak["segments"]
    return None


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    garak_name: str = Form(...)  # "이채", "사채", "육채", "칠채" 중 하나
):
    seg_list = get_segments_by_garak_name(garak_name)
    if seg_list is None:
        return {"error": f"'{garak_name}' 가락을 gold_labels.json에서 찾을 수 없어요."}

    # 1. 업로드된 파일 임시 저장
    with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    converted_path = tmp_path + ".wav"

    try:
        # 2. imageio_ffmpeg으로 webm -> wav 변환 (브라우저 녹음은 webm이라 librosa가 바로 못 읽음)
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg_exe, "-i", tmp_path, converted_path, "-y"],
            capture_output=True
        )

        # 3. librosa로 오디오 로드
        y, sr = librosa.load(converted_path, sr=None)

        # 4. 타격 시점 검출
        hit_times = librosa.onset.onset_detect(y=y, sr=sr, units="time").tolist()

        # 5. 소단락별로 분석
        segment_results = [analyze_segment(hit_times, seg) for seg in seg_list]

        # 박자 비교가 의미 있는 구간(hit_count > 1)만 평균 오차에 반영
        scored = [s for s in segment_results if s.get("hit_count_error_ratio") is not None]
        avg_error_ratio = (
            round(sum(s["hit_count_error_ratio"] for s in scored) / len(scored), 3)
            if scored else None
        )

        return {
            "garak_name": garak_name,
            "total_detected_hits": len(hit_times),
            "segment_results": segment_results,
            "avg_hit_count_error_ratio": avg_error_ratio
        }

    finally:
        os.unlink(tmp_path)
        if os.path.exists(converted_path):
            os.unlink(converted_path)