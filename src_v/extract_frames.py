import cv2
import os

video_path = "data_v/raw_videos/roll1.mp4"
output_folder = "data_v/extracted_frames"

os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)

frame_interval = int(fps)  # save 1 frame per second

count = 0
saved = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    if count % frame_interval == 0:
        filename = f"{output_folder}/frame_{saved:04d}.jpg"
        cv2.imwrite(filename, frame)
        saved += 1

    count += 1

cap.release()

print(f"Saved {saved} frames")