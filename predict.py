import argparse
from pathlib import Path
from typing import Iterator, Optional
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with YOLOv12.")
    parser.add_argument(
        "--weights",
        default="./yolo12n.pt",
        help="Weights path",
    )
    parser.add_argument(
        "--source",
        default="https://baslarlabs.ae/video_feed",
        help="Image/dir/video source (path, webcam index, or URL)",
    )
    parser.add_argument(
        "--login-url",
        default="https://baslarlabs.ae/login",
        help="Login URL for form-based auth (only used with --username/--password).",
    )
    parser.add_argument("--username", default=None, help="Login username for form auth")
    parser.add_argument("--password", default=None, help="Login password for form auth")
    parser.add_argument(
        "--fps",
        type=float,
        default=15.0,
        help="FPS for output video when reading MJPEG via login",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames when using login stream (0 = unlimited)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--conf", type=float, default=0.80, help="Confidence threshold")
    parser.add_argument("--project", default="output", help="Output root directory")
    parser.add_argument("--name", default="predict", help="Run name under project dir")
    return parser.parse_args()


def _is_url(source: str) -> bool:
    return source.startswith("http://") or source.startswith("https://")


def _mjpeg_frames(session, url: str, timeout: int = 15) -> Iterator[bytes]:
    """Yield JPEG frames from an MJPEG stream, auto-reconnecting on broken chunks."""
    while True:
        try:
            print(f"[stream] Connecting to {url} ...")
            with session.get(url, stream=True, timeout=timeout) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(f"Stream request failed: HTTP {resp.status_code}")
                print(f"[stream] Connected (HTTP {resp.status_code}). Waiting for frames...")
                data = b""
                for chunk in resp.iter_content(chunk_size=1024):
                    if not chunk:
                        continue
                    data += chunk
                    while True:
                        start = data.find(b"\xff\xd8")
                        if start == -1:
                            break
                        end = data.find(b"\xff\xd9", start + 2)
                        if end == -1:
                            break
                        frame = data[start : end + 2]
                        data = data[end + 2 :]
                        yield frame
                    if len(data) > 2_000_000:
                        data = data[-1_000_000:]
        except Exception as exc:
            # Connection can drop on chunked MJPEG streams; pause and retry.
            print(f"[stream] Connection dropped ({exc}). Reconnecting in 1s...")
            time.sleep(1)
            continue


def main() -> None:
    args = parse_args()
    out_dir = Path(args.project) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "Prediections_run"
    frames_dir.mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is not installed. Run: pip install ultralytics"
        ) from exc

    model = YOLO(args.weights)

    # If we have login credentials for a URL source, handle form auth + MJPEG manually.
    if _is_url(args.source) and args.username and args.password:
        try:
            import requests
        except ImportError as exc:
            raise SystemExit("requests is not installed. Run: pip install requests") from exc
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise SystemExit(
                "opencv-python and numpy are required for MJPEG streams."
            ) from exc

        session = requests.Session()
        print(f"[auth] Logging in to {args.login_url} ...")
        login_resp = session.post(
            args.login_url,
            data={"username": args.username, "password": args.password},
            allow_redirects=True,
            timeout=15,
        )
        if login_resp.status_code >= 400:
            raise SystemExit(f"Login failed: HTTP {login_resp.status_code}")
        print(f"[auth] Login OK (HTTP {login_resp.status_code}).")

        output_path = out_dir / "stream.mp4"
        writer: Optional[cv2.VideoWriter] = None
        frame_count = 0
        print("[detect] Ready to detect. Starting stream processing...")
        for jpg in _mjpeg_frames(session, args.source, timeout=15):
            arr = np.frombuffer(jpg, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(args.fps),
                    (w, h),
                )
                if not writer.isOpened():
                    raise SystemExit("Failed to open output video writer.")
                print(f"[detect] Stream running. Saving to {output_path}")

            results = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                verbose=False,
            )
            annotated = results[0].plot()
            writer.write(annotated)
            cv2.imwrite(str(frames_dir / f"frame_{frame_count:06d}.jpg"), annotated)

            frame_count += 1
            if args.max_frames and frame_count >= args.max_frames:
                break

        if writer is not None:
            writer.release()
        print(f"Saved annotated stream to {output_path}")
        return

    # Default Ultralytics pipeline for local paths/webcams/URLs without login.
    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        project=args.project,
        name=args.name,
        save=True,
    )


if __name__ == "__main__":
    main()
