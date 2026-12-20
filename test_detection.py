"""Analyse recorded traffic and export a frame log, crossings and annotated video."""
import argparse
import csv
import json
import statistics
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
from ultralytics import YOLO

from vehicle_tracking import RiderSupport, VOTE_FRAMES, majority, track_frame

ROOT = Path(__file__).resolve().parent
VIDEO_PATH = ROOT / "data" / "traffic.mp4"
MODEL_PATH = ROOT / "yolo11s.pt"
OUTPUT_PATH = ROOT / "outputs" / "processed_traffic.mp4"

FRAME_WIDTH = 405
FRAME_HEIGHT = 720
LINE_Y = 550

# Congestion configuration
MAX_REFERENCE_VEHICLES = 25
REFERENCE_SPEED = 80

DENSITY_WEIGHT = 0.5
SPEED_WEIGHT = 0.5

MODERATE_THRESHOLD = 45
HIGH_THRESHOLD = 75

congestion_colors = {
    "Low": (80, 220, 80),
    "Moderate": (0, 180, 255),
    "High": (60, 60, 255),
    "Unknown": (180, 180, 180)
}

# ==============================
# Congestion Score Engine
# ==============================

def calculate_congestion_score(
    current_vehicles,
    average_speed
):

    if current_vehicles == 0:
        return 0.0, "Low"

    if average_speed is None:
        return None, "Unknown"

    # Normalize vehicle count
    density_factor = min(
        max(
            current_vehicles / MAX_REFERENCE_VEHICLES,
            0
        ),
        1
    )

    # Normalize movement speed
    speed_factor = 1 - min(
        max(
            average_speed / REFERENCE_SPEED,
            0
        ),
        1
    )

    # Calculate congestion score
    score = 100 * (
        density_factor * DENSITY_WEIGHT
        + speed_factor * SPEED_WEIGHT
    )

    score = round(score, 2)

    # Classify congestion level
    if score >= HIGH_THRESHOLD:
        level = "High"

    elif score >= MODERATE_THRESHOLD:
        level = "Moderate"

    else:
        level = "Low"

    return score, level

def draw_transparent_panel(
    frame,
    start_point,
    end_point,
    opacity=0.80
):

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        start_point,
        end_point,
        (24, 20, 16),
        -1
    )

    cv2.addWeighted(
        overlay,
        opacity,
        frame,
        1 - opacity,
        0,
        frame
    )


# ==============================
# Text Drawing Function
# ==============================

def draw_text(
    frame,
    text,
    position,
    size=0.5,
    color=(255, 255, 255),
    thickness=1
):

    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        thickness,
        cv2.LINE_AA
    )


# ==============================
# Statistics Panel
# ==============================

def draw_statistics_panel(
    frame,
    total,
    current,
    flow,
    average_speed,
    level,
    score,
    video_time
):

    white = (255, 255, 255)
    muted = (190, 190, 190)

    status_color = congestion_colors.get(
        level,
        (180, 180, 180)
    )

    # Main background
    draw_transparent_panel(
        frame,
        (10, 10),
        (395, 165),
        opacity=0.82
    )

    # Title
    title = "SMART TRAFFIC INTELLIGENCE"

    title_width = cv2.getTextSize(
        title,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        1
    )[0][0]

    title_x = (
        FRAME_WIDTH - title_width
    ) // 2

    draw_text(
        frame,
        title,
        (title_x, 32),
        size=0.55
    )

    cv2.line(
        frame,
        (20, 43),
        (385, 43),
        (100, 100, 100),
        1
    )

    # Total vehicles
    draw_text(
        frame,
        "TOTAL VEHICLES",
        (25, 65),
        size=0.38,
        color=muted
    )

    draw_text(
        frame,
        str(total),
        (25, 88),
        size=0.70,
        thickness=2
    )

    # Current vehicles
    draw_text(
        frame,
        "CURRENT VEHICLES",
        (215, 65),
        size=0.38,
        color=muted
    )

    draw_text(
        frame,
        str(current),
        (215, 88),
        size=0.70,
        thickness=2
    )

    # Traffic flow
    draw_text(
        frame,
        "TRAFFIC FLOW",
        (25, 115),
        size=0.38,
        color=muted
    )

    draw_text(
        frame,
        f"{flow:.1f} veh/min",
        (25, 141),
        size=0.55
    )

    # Average speed
    draw_text(
        frame,
        "AVERAGE SPEED",
        (215, 115),
        size=0.38,
        color=muted
    )

    speed_text = (
        f"{average_speed:.1f} px/s"
        if average_speed is not None
        else "N/A"
    )

    draw_text(
        frame,
        speed_text,
        (215, 141),
        size=0.55
    )

    # ==============================
    # Congestion Status Panel
    # ==============================

    draw_transparent_panel(
        frame,
        (10, 172),
        (395, 230),
        opacity=0.82
    )

    cv2.circle(
        frame,
        (25, 188),
        5,
        status_color,
        -1,
        cv2.LINE_AA
    )

    draw_text(
        frame,
        f"CONGESTION: {level.upper()}",
        (38, 193),
        size=0.45,
        color=status_color
    )

    # Video time
    time_text = f"{video_time:.2f} s"

    time_width = cv2.getTextSize(
        time_text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        1
    )[0][0]

    draw_text(
        frame,
        time_text,
        (385 - time_width, 193),
        size=0.42
    )

    # Congestion score
    score_text = (
        f"SCORE: {score:.1f}/100"
        if score is not None
        else "SCORE: N/A"
    )

    draw_text(
        frame,
        score_text,
        (20, 218),
        size=0.40,
        color=status_color
    )

    # Score progress bar background
    cv2.rectangle(
        frame,
        (160, 207),
        (385, 218),
        (75, 75, 75),
        -1
    )

    # Score progress bar value
    if score is not None and score > 0:

        bar_width = int(
            225 * score / 100
        )

        cv2.rectangle(
            frame,
            (160, 207),
            (160 + bar_width, 218),
            status_color,
            -1
        )


def analyse(video_path, preview=True, *, destination=ROOT, progress=None, line_ratio=LINE_Y / FRAME_HEIGHT):
    """Write one recording to destination. A progress callback may raise to cancel."""
    destination = Path(destination)
    output_path = destination / "outputs" / "processed_traffic.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    line_y = round(FRAME_HEIGHT * line_ratio)
    if not 0 < line_y < FRAME_HEIGHT:
        raise ValueError("The counting line must lie inside the image.")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    model = YOLO(MODEL_PATH)

    model.add_callback("on_predict_postprocess_end", RiderSupport())
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Unable to open traffic video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise RuntimeError("Invalid video FPS.")


    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    source_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if min(source_w, source_h) <= 0:
        cap.release()
        raise ValueError("Invalid video dimensions.")
    # Keep the original aspect ratio. The panel needs room on very narrow clips.
    image_width = max(2, round(source_w * FRAME_HEIGHT / source_h))
    canvas_width = max(FRAME_WIDTH, image_width)
    canvas_width += canvas_width % 2
    left = (canvas_width - image_width) // 2
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (canvas_width, FRAME_HEIGHT)
    )

    if not out.isOpened():
        cap.release()
        out.release()
        raise RuntimeError("Unable to create output video.")


    processed_frames = 0

    vehicle_sum = max_vehicles = 0

    elapsed_time = 0
    traffic_flow = 0

    congestion_level = "Unknown"
    congestion_score = None

    vehicle_count = 0
    away_count = 0
    toward_count = 0

    previous_positions = {}
    previous_centers = {}
    speed_history = {}

    counted_ids = set()

    vehicle_types = {
        "car": 0,
        "truck": 0,
        "bus": 0,
        "motorcycle": 0
    }
    csv_file = open(
        destination / "traffic_data.csv",
        "w",
        newline="",
        encoding="utf-8"
    )

    csv_writer = csv.writer(csv_file)

    csv_writer.writerow([
        "Time",
        "Total Vehicles",
        "Moving Away",
        "Moving Toward",
        "Cars",
        "Trucks",
        "Buses",
        "Motorcycles",
        "Traffic Flow",
        "Current Vehicles",
        "Average Vehicles",
        "Peak Vehicles",
        "Average Speed",
        "Congestion Level",
        "Congestion Score"
    ])

    votes = defaultdict(deque)
    timings = []
    crossings = []
    start_time = time.perf_counter()

    try:
        if progress:
            progress(0, total_frames, 0.0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            processed_frames += 1
            t0 = time.perf_counter()
            result = track_frame(model, frame)
            timings.append(time.perf_counter() - t0)

            # Plot and count the same voted class. Keep the original tracker data intact.
            boxes = result.boxes
            raw_classes = {}
            if boxes.is_track:
                voted = boxes.data.clone()
                for row in voted:
                    tid = int(row[4].item())
                    raw_classes[tid] = int(row[-1].item())
                    row[-1] = majority(votes[tid], processed_frames, raw_classes[tid])
                result.update(boxes=voted)
                boxes = result.boxes
            if processed_frames % 50 == 0:
                print(f"{processed_frames} frames, {vehicle_count} crossings", flush=True)
                for tid in list(previous_centers):
                    if processed_frames - previous_centers[tid][2] > 120:
                        for cache in (previous_centers, previous_positions, speed_history, votes):
                            cache.pop(tid, None)

            current_vehicles = len(boxes)

            vehicle_sum += current_vehicles
            average_vehicles = vehicle_sum / processed_frames
            max_vehicles = max(max_vehicles, current_vehicles)

            # Draw Detection Boxes

            annotated_frame = result.plot(conf=False)

            annotated_frame = cv2.resize(
                annotated_frame,
                (image_width, FRAME_HEIGHT)
            )
            if canvas_width != image_width:
                annotated_frame = cv2.copyMakeBorder(
                    annotated_frame, 0, 0, left, canvas_width - image_width - left,
                    cv2.BORDER_CONSTANT, value=(20, 20, 20)
                )

            scale_x = (
                image_width / frame.shape[1]
            )

            scale_y = (
                FRAME_HEIGHT / frame.shape[0]
            )

            current_speeds = []

            # Analyze Vehicles

            for box in boxes:

                if box.id is None:
                    continue

                track_id = int(box.id.item())

                class_id = int(box.cls.item())

                vehicle_type = model.names[
                    class_id
                ]

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                # Calculate vehicle center
                cx = left + int(
                    ((x1 + x2) / 2) * scale_x
                )

                cy = int(
                    ((y1 + y2) / 2) * scale_y
                )

                # Speed Estimation

                if track_id in previous_centers:

                    px, py, previous_frame = (
                        previous_centers[track_id]
                    )

                    distance = (
                        (cx - px) ** 2
                        + (cy - py) ** 2
                    ) ** 0.5

                    frame_difference = (
                        processed_frames
                        - previous_frame
                    )

                    time_difference = (
                        frame_difference / fps
                    )

                    speed = (
                        distance / time_difference
                        if time_difference > 0
                        else 0
                    )

                    if track_id not in speed_history:

                        speed_history[track_id] = []

                    speed_history[track_id].append(
                        speed
                    )

                    if len(speed_history[track_id]) > 10:

                        speed_history[track_id].pop(0)

                    smoothed_speed = (
                        sum(speed_history[track_id])
                        / len(speed_history[track_id])
                    )

                    current_speeds.append(
                        smoothed_speed
                    )

                    draw_text(
                        annotated_frame,
                        f"{smoothed_speed:.1f} px/s",
                        (cx + 5, cy + 15),
                        size=0.35,
                        color=(0, 255, 255)
                    )

                previous_centers[track_id] = (
                    cx,
                    cy,
                    processed_frames
                )

                cv2.circle(
                    annotated_frame,
                    (cx, cy),
                    3,
                    (0, 0, 255),
                    -1
                )


                previous_y = previous_positions.get(track_id)
                previous_positions[track_id] = cy
                if previous_y is None or track_id in counted_ids:
                    continue
                if previous_y > line_y >= cy:
                    direction = "away"
                    away_count += 1
                elif previous_y < line_y <= cy:
                    direction = "toward"
                    toward_count += 1
                else:
                    continue
                counted_ids.add(track_id)
                vehicle_count += 1
                vehicle_types[vehicle_type] += 1
                crossings.append([processed_frames, round(processed_frames / fps, 3),
                                  track_id, cx, cy, direction, model.names[raw_classes[track_id]],
                                  vehicle_type, len(votes[track_id])])
                print("Crossing", crossings[-1], flush=True)

            # Average Speed

            average_speed = (
                sum(current_speeds)
                / len(current_speeds)
                if current_speeds
                else None
            )

            # New Congestion Score

            congestion_score, congestion_level = (
                calculate_congestion_score(
                    current_vehicles,
                    average_speed
                )
            )

            # Counting Line

            cv2.line(
                annotated_frame,
                (0, line_y),
                (canvas_width - 1, line_y),
                (0, 255, 0),
                2
            )

            # Traffic Flow

            elapsed_time = (
                processed_frames / fps
            )

            traffic_flow = (
                (vehicle_count / elapsed_time) * 60
                if elapsed_time > 0
                else 0
            )

            # Save Traffic Data

            csv_writer.writerow([

                round(elapsed_time, 3),

                vehicle_count,

                away_count,

                toward_count,

                vehicle_types["car"],

                vehicle_types["truck"],

                vehicle_types["bus"],

                vehicle_types["motorcycle"],

                round(traffic_flow, 2),

                current_vehicles,

                round(average_vehicles, 2),

                max_vehicles,

                round(average_speed, 2)
                if average_speed is not None
                else "",

                congestion_level,

                congestion_score
                if congestion_score is not None
                else ""

            ])

            # Draw Statistics Panel

            draw_statistics_panel(
                annotated_frame,
                total=vehicle_count,
                current=current_vehicles,
                flow=traffic_flow,
                average_speed=average_speed,
                level=congestion_level,
                score=congestion_score,
                video_time=elapsed_time
            )

            # Save and Display Video

            out.write(annotated_frame)
            if progress:
                progress(processed_frames, total_frames, time.perf_counter() - start_time)

            if preview:
                cv2.imshow(
                    "Vehicle Detection",
                    annotated_frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27:
                    break

                if cv2.getWindowProperty(
                    "Vehicle Detection",
                    cv2.WND_PROP_VISIBLE
                ) < 1:
                    break

    finally:
        cap.release()
        out.release()
        csv_file.close()
        if preview:
            cv2.destroyAllWindows()

    if not timings:
        raise RuntimeError("No frames decoded.")
    with (destination / "outputs" / "crossings.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Frame", "Time", "Track ID", "X", "Y", "Direction",
                         "Instant class", "Voted class", "Observations"])
        writer.writerows(crossings)

    warmup = 10 if len(timings) > 10 else 0
    sample = timings[warmup:]
    metrics = {
        "model": MODEL_PATH.stem,
        "line_y": line_y,
        "frame_height": FRAME_HEIGHT,
        "line_percent": round(100 * line_y / FRAME_HEIGHT, 1),
        "vote_frames": VOTE_FRAMES,
        "frames": processed_frames,
        "count": vehicle_count,
        "types": vehicle_types,
        "video_seconds": elapsed_time,
        "warmup_frames": warmup,
        "warm_fps": 1 / statistics.mean(sample),
        "warm_mean_ms": statistics.mean(sample) * 1000,
        "warm_median_ms": statistics.median(sample) * 1000,
        "track_seconds": sum(timings),
        "processing_seconds": time.perf_counter() - start_time,
    }
    (destination / "outputs" / "processing_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    print(f"Moving away: {away_count}, moving toward: {toward_count}")
    print(f"Traffic flow: {traffic_flow:.2f} veh/min")
    print(f"Final congestion: {congestion_level} ({congestion_score})")
    print("Output:", output_path)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=VIDEO_PATH)
    parser.add_argument("--headless", action="store_true", help="Process without preview")
    args = parser.parse_args()
    analyse(args.video, preview=not args.headless)
