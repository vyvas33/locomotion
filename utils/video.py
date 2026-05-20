"""Minimal mp4 recorder: owns an ffmpeg subprocess, accepts RGB frames."""
import subprocess


class VideoRecorder:
    def __init__(self, out_path, fps=60, width=960, height=540):
        self.width  = width
        self.height = height
        self._ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y",
             "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps),
             "-i", "-", "-an",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast",
             str(out_path)],
            stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )

    def capture(self, frame):
        """frame: HxWx3 uint8 RGB ndarray."""
        self._ffmpeg.stdin.write(frame.tobytes())

    def close(self):
        self._ffmpeg.stdin.close()
        self._ffmpeg.wait()
