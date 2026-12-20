import cv2

video_path = "data/traffic.mp4"

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
delay = max(1, round(1000 / fps)) if fps > 0 else 33
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = frame_count / fps if fps > 0 else 0

print("Width:", width)
print("Height:", height)
print("FPS:", fps)
print("Total Frames:", frame_count)
print("Duration:", round(duration, 2), "seconds")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame, (405, 720))
    cv2.line(frame, (0, 550), (404, 550), (0, 255, 0), 3)

    cv2.imshow("Traffic Analysis", frame)

    key = cv2.waitKey(delay) & 0xFF

    if key == ord("q") or key == 27:
        break

    if cv2.getWindowProperty("Traffic Analysis", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()