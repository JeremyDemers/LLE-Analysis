"""Camera capture workflow for LLE vial analysis."""

import os
import time
from pathlib import Path

import cv2

from core import lleSettings
from core.lleFunctions import (
    detect_feature_similarities,
    dist_map,
    env_value,
    load_toml,
    project_path,
    remove_full_images,
    remove_study_images,
    remove_temp_excel_images,
    save_image,
)
from core.logger_config import configure_logger
from detect import detect

logger = configure_logger(__name__)
config = load_toml()
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WELL_POSITIONS = (
    "00",
    "A1",
    "A2",
    "A3",
    "A4",
    "A5",
    "A6",
    "A7",
    "A8",
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
    "C7",
    "C8",
    "D1",
    "D2",
    "D3",
    "D4",
    "D5",
    "D6",
    "D7",
    "D8",
    "E1",
    "E2",
    "E3",
    "E4",
    "E5",
    "E6",
    "E7",
    "E8",
    "F1",
    "F2",
    "F3",
    "F4",
    "F5",
    "F6",
    "F7",
    "F8",
)


def _camera_source(value: str):
    return int(value) if value.isdigit() else value


def _open_camera(source, resolution: int):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    camera = cv2.VideoCapture(source, backend)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, resolution)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open camera source {source!r}")
    return camera


def _read_frame(camera, context: str):
    success, frame = camera.read()
    if not success or frame is None:
        raise RuntimeError(f"Camera stopped while {context}")
    return frame


def _reset_display() -> None:
    white = cv2.imread(str(PROJECT_ROOT / "static" / "img" / "white.jpg"))
    if white is not None:
        cv2.imwrite(str(PROJECT_ROOT / "static" / "img" / "display.jpg"), white)


def _remove_if_present(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Could not remove %s: %s", path, exc)


def go(email: str, expno: str, vials: int) -> None:
    """Capture the requested number of vials, then run model inference."""
    vial_count = int(vials)
    if not 1 <= vial_count <= 48:
        raise ValueError("vials must be between 1 and 48")

    remove_temp_excel_images()
    remove_study_images()
    remove_full_images()

    count_path = project_path(config["count_path"], "excel/count_images")
    count_path.mkdir(parents=True, exist_ok=True)
    next_image_file = count_path / "next image.txt"
    finished_image_file = count_path / "finished image.txt"

    image_count = 1
    plate_count = 1
    snapshot = False
    markup_frame = None
    run_started = time.monotonic()
    timeout_seconds = 180
    image_resolution = 800
    motion_threshold = 25.0
    how_good = 0
    font = cv2.FONT_HERSHEY_COMPLEX
    should_analyze = False

    source = _camera_source(env_value("VIDEO_CAM", "0"))
    camera = _open_camera(source, image_resolution)
    logger.info("Video capture started from source %r", source)

    try:
        previous_frame = _read_frame(camera, "initializing motion detection")
        latest_frame = _read_frame(camera, "initializing motion detection")

        while True:
            messages = list(lleSettings.messages)
            cancelled = "cancel" in messages or "stopped" in lleSettings.run_status
            completed = (
                len([message for message in messages if message != "cancel"])
                >= vial_count
            )
            timed_out = time.monotonic() - run_started > timeout_seconds

            if cancelled or completed or timed_out:
                if timed_out:
                    logger.info("Closing due to inactivity")
                    lleSettings.messages = ["cancel"]
                    _remove_if_present(next_image_file)
                    _remove_if_present(finished_image_file)
                should_analyze = image_count > 1
                break

            if "running" not in lleSettings.run_status:
                time.sleep(0.1)
                continue

            frame = _read_frame(camera, "capturing a vial")
            frame_basic = frame.copy()
            result = frame.copy()

            if snapshot:
                snapshot = False
                if markup_frame is None:
                    raise RuntimeError("Snapshot requested without a prepared frame")
                lleSettings.messages.append(WELL_POSITIONS[plate_count])
                plate_count += 1
                image_num = f"{image_count:06d}"
                logger.info("Captured vial image %s", image_num)
                cv2.imwrite(
                    str(PROJECT_ROOT / "static" / "img" / "display.jpg"), result
                )
                save_image(image_num, ".jpg", expno, frame_basic)
                finished_image_file.touch()
                image_count += 1

            distance = dist_map(previous_frame, frame)
            previous_frame, latest_frame = latest_frame, frame
            smoothed = cv2.GaussianBlur(distance, (9, 9), 0)
            _, standard_deviation = cv2.meanStdDev(smoothed)
            deviation = float(standard_deviation[0, 0])
            motion_detected = deviation > motion_threshold

            status_text = "Motion Detected" if motion_detected else "Still"
            status_color = (50, 0, 255) if motion_detected else (20, 200, 20)
            cv2.putText(result, status_text, (5, 30), font, 0.75, status_color)
            cv2.putText(
                result,
                f"stDev: {deviation:.2f} threshold: {motion_threshold:.2f} "
                f"matches: {how_good}",
                (25, 580),
                font,
                0.75,
                (50, 0, 255),
            )
            cv2.imwrite(str(PROJECT_ROOT / "static" / "img" / "display.jpg"), result)

            ready_photo, how_good = detect_feature_similarities(result)
            if not motion_detected and ready_photo and not snapshot:
                run_started = time.monotonic()
                logger.info("Vial stable; focusing camera")
                time.sleep(0.8)
                cv2.putText(result, "Photo", (710, 30), font, 0.80, (200, 0, 100))
                cv2.imwrite(
                    str(PROJECT_ROOT / "static" / "img" / "display.jpg"), result
                )
                markup_frame = frame_basic.copy()
                snapshot = True
    finally:
        camera.release()
        _reset_display()
        logger.info("Video capture stopped after %s image(s)", image_count - 1)

    if should_analyze:
        detect(email, expno, vial_count)
    lleSettings.messages = ["cancel"]
