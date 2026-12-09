import cv2
import os
import json

def extract_frames(video_path, output_folder, sample_rate_fps=1):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    if not os.path.exists(video_path):
        print(f"Error: Video file mili hi nahi is path par -> {video_path}")
        print("Check karo ki 'data/videos' folder mein video ka naam 'sample.mp4' hi hai na?")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Video file open nahi ho saki: {video_path}")
        return

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / video_fps if video_fps > 0 else 0

    print(f"Video Loaded: {os.path.basename(video_path)}")
    print(f"Total Duration: {duration_sec:.2f}s | Native FPS: {video_fps:.2f}")

    frame_interval = int(round(video_fps / sample_rate_fps)) if video_fps > 0 else 30
    current_frame = 0
    saved_count = 0
    metadata = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if current_frame % frame_interval == 0:
            timestamp_sec = round(current_frame / video_fps, 2)
            frame_filename = f"frame_{saved_count:04d}_{timestamp_sec}s.jpg"
            frame_path = os.path.join(output_folder, frame_filename)

            cv2.imwrite(frame_path, frame)

            metadata.append({
                "frame_id": saved_count,
                "timestamp": timestamp_sec,
                "file_path": frame_path
            })
            saved_count += 1

        current_frame += 1

    cap.release()

    metadata_path = os.path.join(output_folder, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"Extraction Complete! Total frames saved: {saved_count}")
    print(f"Metadata saved at: {metadata_path}")

if __name__ == "__main__":
    VIDEO_FILE = os.path.join("data", "videos", "sample.mp4")
    OUTPUT_DIR = os.path.join("data", "frames")
    extract_frames(VIDEO_FILE, OUTPUT_DIR, sample_rate_fps=1)