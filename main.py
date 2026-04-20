from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import librosa
import numpy as np
import tempfile
import os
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
    return {"message": "풍물 AI 분석 서버 실행 중!"}

@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    transitions: str = ""  # "7,37,57,72,74,90,..." 형태로 받아요
):
    # 1. 업로드된 파일 임시 저장
    with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    converted_path = tmp_path + ".wav"

    try:

        # imageio_ffmpeg으로 변환
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        import subprocess
        subprocess.run(
            [ffmpeg_exe, "-i", tmp_path, converted_path, "-y"],
            capture_output=True
        )
        # 2. librosa로 오디오 로드
        y, sr = librosa.load(converted_path, sr=None)




        # 3. 타격 시점 검출
        onset_frames = librosa.onset.onset_detect(y=y, sr=sr, units='time')
        hit_times = onset_frames.tolist()

        # 4. 기준 박자와 오차 계산
        transition_times = [int(t) for t in transitions.split(",") if t]
        errors = []

        for ref_time in transition_times:
            # 기준 시점 근처 타격 찾기 (±2초 범위)
            nearby = [h for h in hit_times if abs(h - ref_time) <= 2]
            if nearby:
                closest = min(nearby, key=lambda h: abs(h - ref_time))
                error = abs(closest - ref_time)
                errors.append({"time": ref_time, "error": round(error, 3)})

        avg_error = round(np.mean([e["error"] for e in errors]), 3) if errors else 0

        # 5. 간단한 피드백 생성
        if avg_error < 0.3:
            feedback = "훌륭해요! 박자가 매우 안정적이에요 🎉"
        elif avg_error < 0.7:
            feedback = "괜찮아요! 조금 더 연습하면 완벽해질 거예요 💪"
        else:
            feedback = "박자가 많이 흔들렸어요. 천천히 다시 연습해봐요 🎵"

        return {
            "hit_times": hit_times,
            "transition_errors": errors,
            "avg_error": avg_error,
            "feedback": feedback,
            "total_hits": len(hit_times)
        }

    finally:
        os.unlink(tmp_path)
        if os.path.exists(converted_path):
            os.unlink(converted_path)