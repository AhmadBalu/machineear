"""Render the browser dashboard walkthrough. See the README for dependencies."""
from pathlib import Path
import os
import subprocess
import tempfile
import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FPS = 15


def main():
    dest = ROOT / "dist" / "dashboard_walkthrough.mp4"
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
        tmp = Path(directory)
        with subprocess.Popen(["node", str(ROOT/"demo/walkthrough.cjs"), directory],
                              stdout=subprocess.PIPE) as proc:
            with av.open(str(tmp/"walk.mp4"), "w", options={"movflags": "+faststart"}) as output:
                video = output.add_stream("libx264", rate=FPS)
                video.width, video.height, video.pix_fmt = 1280, 720, "yuv420p"
                video.options = {"crf": "17", "preset": "veryfast", "threads": "4"}
                audio = output.add_stream("aac", rate=16000)
                audio.layout = "mono"
                audio.bit_rate = 64000
                count = 0
                while True:
                    buf = proc.stdout.read(1280*720*4)
                    if not buf:
                        break
                    rgb = np.frombuffer(buf, np.uint8).reshape(720, 1280, 4)
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgba")
                    frame.pts = count
                    output.mux(video.encode(frame))
                    count += 1
                if proc.wait() or count != 76*FPS:
                    raise RuntimeError(f"Incomplete render: {count} frames")
                output.mux(video.encode())
                pcm = np.fromfile(tmp/"audio.pcm", dtype="<i2")
                assert len(pcm)*FPS == count*16000
                for i in range(0, len(pcm), 1024):
                    chunk = av.AudioFrame.from_ndarray(pcm[None, i:i+1024], format="s16", layout="mono")
                    chunk.sample_rate, chunk.pts = 16000, i
                    output.mux(audio.encode(chunk))
                output.mux(audio.encode())
        os.replace(tmp/"walk.mp4", dest)


if __name__ == "__main__":
    main()
