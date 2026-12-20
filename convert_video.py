import imageio_ffmpeg
import subprocess

# Get FFmpeg executable
ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

# Video paths
input_video = "outputs/processed_traffic.mp4"
output_video = "outputs/processed_traffic_web.mp4"

# Convert video to H.264
subprocess.run([
    ffmpeg_path,
    "-y",
    "-i", input_video,
    "-c:v", "libx264",
    "-pix_fmt", "yuv420p",
    "-movflags", "+faststart",
    output_video
], check=True)

print("Video converted successfully!")