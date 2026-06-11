#!/usr/bin/env python3
"""
Read a video/camera stream, detect hand landmarks with MediaPipe Hands, and draw them.

Examples:
  python detect_hand_landmarks.py --input hand.mp4 --output out.mp4 --csv points.csv
  python detect_hand_landmarks.py --input 0 --show
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2


def import_mediapipe():
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: mediapipe\n"
            "MediaPipe may not support Python 3.13. If install fails, create a Python 3.10/3.11 env, then run:\n"
            "  python -m pip install mediapipe opencv-python\n"
        ) from exc
    return mp


def parse_input(value: str):
    if value.isdigit():
        return int(value)
    return value


def draw_landmark_ids(frame, hand_landmarks, image_width: int, image_height: int) -> None:
    for idx, landmark in enumerate(hand_landmarks.landmark):
        x = int(landmark.x * image_width)
        y = int(landmark.y * image_height)
        cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)
        cv2.putText(
            frame,
            str(idx),
            (x + 4, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            str(idx),
            (x + 4, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def open_csv(path: str | None):
    if not path:
        return None, None

    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_file = csv_path.open("w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(
        [
            "frame_id",
            "hand_id",
            "handedness",
            "handedness_score",
            "landmark_id",
            "x_norm",
            "y_norm",
            "z_rel",
            "u_px",
            "v_px",
        ]
    )
    return csv_file, writer


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Detect and draw 21 MediaPipe hand landmarks on a video."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Video path or camera index, for example: hand.mp4 or 0.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output video path with landmarks drawn.",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional CSV path for per-frame landmark coordinates.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show preview window. Press q to quit.",
    )
    parser.add_argument("--max-hands", type=int, default=1)
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument(
        "--model-complexity",
        type=int,
        default=1,
        choices=[0, 1],
        help="0 is faster, 1 is more accurate.",
    )
    args = parser.parse_args()

    mp = import_mediapipe()
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(parse_input(args.input))
    if not cap.isOpened():
        print(f"Failed to open input: {args.input}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1e-6:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            print(f"Failed to open output writer: {args.output}", file=sys.stderr)
            return 1

    csv_file, csv_writer = open_csv(args.csv)

    frame_id = 0
    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=args.max_hands,
            model_complexity=args.model_complexity,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        ) as hands:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                image_height, image_width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)
                rgb.flags.writeable = True

                if results.multi_hand_landmarks:
                    handedness_list = results.multi_handedness or []
                    for hand_id, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        handedness = ""
                        handedness_score = 0.0
                        if hand_id < len(handedness_list):
                            category = handedness_list[hand_id].classification[0]
                            handedness = category.label
                            handedness_score = category.score

                        mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                            mp_styles.get_default_hand_landmarks_style(),
                            mp_styles.get_default_hand_connections_style(),
                        )
                        draw_landmark_ids(frame, hand_landmarks, image_width, image_height)

                        label = f"{handedness} {handedness_score:.2f}".strip()
                        if label:
                            cv2.putText(
                                frame,
                                label,
                                (12, 32 + hand_id * 28),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (0, 255, 0),
                                2,
                                cv2.LINE_AA,
                            )

                        if csv_writer:
                            for landmark_id, landmark in enumerate(hand_landmarks.landmark):
                                csv_writer.writerow(
                                    [
                                        frame_id,
                                        hand_id,
                                        handedness,
                                        f"{handedness_score:.6f}",
                                        landmark_id,
                                        f"{landmark.x:.8f}",
                                        f"{landmark.y:.8f}",
                                        f"{landmark.z:.8f}",
                                        f"{landmark.x * image_width:.3f}",
                                        f"{landmark.y * image_height:.3f}",
                                    ]
                                )

                if writer:
                    writer.write(frame)

                if args.show:
                    cv2.imshow("Hand Landmarks", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break

                frame_id += 1

    finally:
        cap.release()
        if writer:
            writer.release()
        if csv_file:
            csv_file.close()
        if args.show:
            cv2.destroyAllWindows()

    print(f"Processed {frame_id} frames.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
