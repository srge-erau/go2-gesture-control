#!/usr/bin/env python3

import os
import json
import time
import math
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
import pyrealsense2 as rs

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

HAND_MODEL = os.path.expanduser(
    "~/go2_hand_models/hand_landmarker.task"
)

POSE_MODEL = os.path.expanduser(
    "~/pose_landmarker_heavy.task"
)

COMMAND_FILE = "/tmp/go2_gesture_command_v2.json"

WIDTH = 640
HEIGHT = 480
FPS = 30

# Gesture confirmation and cooldown
GESTURE_CONFIRM_FRAMES = 3
COMMAND_COOLDOWN = 1.0
COMMAND_REARM_TIME = 1.0

# Hand movement detection
MOTION_WINDOW = 0.50
MOTION_MIN_PIXELS = 24

FOLLOW_WINDOW = 0.75
FOLLOW_MIN_PIXELS = 12

# An arm must be nearly straight for these gestures.
ARM_STRAIGHT_ANGLE = 170.0

# Hand-to-wrist association threshold, normalized image units.
HAND_WRIST_MATCH_DISTANCE = 0.22

# Approximate distance between hand wrist and hip.
HAND_HIP_DISTANCE = 0.22

# Confidence threshold for body landmarks.
LANDMARK_VISIBILITY_THRESHOLD = 0.50


# ============================================================
# GEOMETRY HELPERS
# ============================================================

def distance_2d(a, b):
    if a is None or b is None:
        return float("inf")

    return math.hypot(
        a[0] - b[0],
        a[1] - b[1]
    )


def angle_2d(a, b, c):
    """Return the angle ABC in degrees."""

    if a is None or b is None or c is None:
        return 0.0

    ba = np.array(
        [a[0] - b[0], a[1] - b[1]],
        dtype=float
    )

    bc = np.array(
        [c[0] - b[0], c[1] - b[1]],
        dtype=float
    )

    denom = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denom < 1e-8:
        return 0.0

    cosine = np.dot(ba, bc) / denom
    cosine = np.clip(cosine, -1.0, 1.0)

    return math.degrees(math.acos(cosine))


# ============================================================
# HAND SHAPE CLASSIFICATION
# ============================================================

def classify_hand(lm):
    """
    Classify a MediaPipe hand as:
    Y_HAND, FIST, POINT, PEACE, OPEN, or UNKNOWN.

    This is a first-pass 2D classifier and may need calibration
    for different camera angles and hand orientations.
    """

    if lm is None or len(lm) < 21:
        return "UNKNOWN"

    points = [
        (float(p.x), float(p.y))
        for p in lm
    ]

    wrist = points[0]

    # Finger tip and PIP landmark indices.
    fingers = {
        "index": (8, 6),
        "middle": (12, 10),
        "ring": (16, 14),
        "pinky": (20, 18),
    }

    extended = {}

    for name, (tip_idx, pip_idx) in fingers.items():
        tip_distance = distance_2d(
            points[tip_idx],
            wrist
        )

        pip_distance = distance_2d(
            points[pip_idx],
            wrist
        )

        extended[name] = tip_distance > pip_distance * 1.12

    index = extended["index"]
    middle = extended["middle"]
    ring = extended["ring"]
    pinky = extended["pinky"]

    # Estimate thumb extension relative to the index knuckle.
    # MediaPipe thumb landmarks: 2 (MCP), 3 (IP), 4 (tip).
    thumb_tip_distance = distance_2d(points[4], points[5])
    thumb_joint_distance = distance_2d(points[3], points[5])
    thumb = thumb_tip_distance > thumb_joint_distance * 1.12

    # Y/telephone sign: thumb and pinky extended;
    # index, middle, and ring fingers curled.
    if thumb and pinky and not index and not middle and not ring:
        return "Y_HAND"

    # Index finger extended, other three curled.
    if index and not middle and not ring and not pinky:
        return "POINT"

    # Index and middle extended; ring and pinky curled.
    if index and middle and not ring and not pinky:
        return "PEACE"

    # All four fingers extended.
    if index and middle and ring and pinky:
        return "OPEN"

    # All four fingers curled.
    if not index and not middle and not ring and not pinky:
        return "FIST"

    return "UNKNOWN"


# ============================================================
# PALM ORIENTATION
# ============================================================

def classify_palm(lm):
    """
    Estimate palm orientation from the 3D hand landmarks.

    Returns UP, DOWN, or UNKNOWN.

    The sign depends on camera and hand orientation, so verify
    this experimentally before relying on SIT/LAY_DOWN.
    """

    if lm is None or len(lm) < 21:
        return "UNKNOWN"

    # Palm base, index knuckle, and pinky knuckle.
    wrist = np.array(
        [lm[0].x, lm[0].y, lm[0].z],
        dtype=float
    )

    index_base = np.array(
        [lm[5].x, lm[5].y, lm[5].z],
        dtype=float
    )

    pinky_base = np.array(
        [lm[17].x, lm[17].y, lm[17].z],
        dtype=float
    )

    index_tip = np.array(
        [lm[8].x, lm[8].y, lm[8].z],
        dtype=float
    )

    # Estimate a normal to the palm plane.
    v1 = index_base - wrist
    v2 = pinky_base - wrist

    normal = np.cross(v1, v2)
    magnitude = np.linalg.norm(normal)

    if magnitude < 1e-8:
        return "UNKNOWN"

    normal = normal / magnitude

    # Use the index-finger direction to reduce ambiguity.
    finger_direction = index_tip - index_base

    if np.linalg.norm(finger_direction) < 1e-8:
        return "UNKNOWN"

    # Camera-space depth component is used as a rough orientation cue.
    # This sign may need calibration on your camera.
    if normal[2] > 0.25:
        return "UP"

    if normal[2] < -0.25:
        return "DOWN"

    return "UNKNOWN"
# ============================================================
# BODY LANDMARKS
# ============================================================

def get_pose_points(pose_landmarks):
    """Extract visible body landmarks in normalized image coordinates."""

    if not pose_landmarks:
        return None

    lm = pose_landmarks[0]

    def point(index):
        p = lm[index]

        visibility = getattr(p, "visibility", 1.0)
        presence = getattr(p, "presence", 1.0)

        if visibility < LANDMARK_VISIBILITY_THRESHOLD:
            return None

        if presence < LANDMARK_VISIBILITY_THRESHOLD:
            return None

        if not (
            0.0 <= p.x <= 1.0
            and 0.0 <= p.y <= 1.0
        ):
            return None

        return (
            float(p.x),
            float(p.y)
        )

    return {
        "left_shoulder": point(11),
        "right_shoulder": point(12),
        "left_elbow": point(13),
        "right_elbow": point(14),
        "left_wrist": point(15),
        "right_wrist": point(16),
        "left_hip": point(23),
        "right_hip": point(24),
    }


# ============================================================
# MATCH HAND TO BODY
# ============================================================

def find_arm_side(hand_lm, pose):
    """
    Associate the detected hand with the closest visible body wrist.
    Reject the association if neither wrist is sufficiently close.
    """

    if hand_lm is None or pose is None:
        return None

    hand_wrist = (
        float(hand_lm[0].x),
        float(hand_lm[0].y)
    )

    choices = []

    for side in ("left", "right"):
        wrist = pose.get(f"{side}_wrist")

        if wrist is not None:
            error = distance_2d(hand_wrist, wrist)
            choices.append((error, side))

    if not choices:
        return None

    error, side = min(choices)

    if error > HAND_WRIST_MATCH_DISTANCE:
        return None

    return side


# ============================================================
# ARM POSTURE CHECKS
# ============================================================

def arm_angle(side, pose):
    """Return the shoulder-elbow-wrist angle for the selected arm."""

    if pose is None:
        return None

    shoulder = pose.get(f"{side}_shoulder")
    elbow = pose.get(f"{side}_elbow")
    wrist = pose.get(f"{side}_wrist")

    if (
        shoulder is None
        or elbow is None
        or wrist is None
    ):
        return None

    return angle_2d(
        shoulder,
        elbow,
        wrist
    )


def arm_is_straight(side, pose):
    """
    Require a nearly straight elbow.
    A threshold of 170 degrees allows a small margin for
    landmark estimation noise.
    """

    angle = arm_angle(side, pose)

    if angle is None:
        return False

    return angle >= ARM_STRAIGHT_ANGLE


def arm_is_at_side(side, hand_lm, pose):
    """Check whether the hand is near the hip and below the shoulder."""

    if pose is None or hand_lm is None:
        return False

    hip = pose.get(f"{side}_hip")
    shoulder = pose.get(f"{side}_shoulder")

    if hip is None or shoulder is None:
        return False

    hand_wrist = (
        float(hand_lm[0].x),
        float(hand_lm[0].y)
    )

    return (
        distance_2d(hand_wrist, hip) < HAND_HIP_DISTANCE
        and abs(hand_wrist[0] - hip[0]) < 0.22
        and hand_wrist[1] > shoulder[1]
    )


# ============================================================
# MULTIMODAL GESTURE INTERPRETER
# ============================================================

class GestureInterpreter:

    def __init__(self):
        self.history = deque(maxlen=40)
        self.confirmations = deque(maxlen=GESTURE_CONFIRM_FRAMES)
        self.last_command_time = 0.0
        self.last_issued_command = None
        self.neutral_since = None

    def update(self, hand_lm, pose, now):
        # Always return the same dictionary structure.
        result = {
            "shape": "NO_HAND",
            "palm": "UNKNOWN",
            "arm": "UNKNOWN",
            "candidate": "NONE",
            "command": "NONE",
            "angle": None,
            "side": None,
        }

        if hand_lm is None:
            self.history.clear()
            self.confirmations.clear()
            self.last_issued_command = None
            return result

        shape = classify_hand(hand_lm)
        palm = classify_palm(hand_lm)
        side = find_arm_side(hand_lm, pose)

        angle = None
        straight = False

        if side is not None and pose is not None:
            angle = arm_angle(side, pose)
            straight = arm_is_straight(side, pose)

        result.update({
            "shape": shape,
            "palm": palm,
            "arm": (
                "STRAIGHT" if straight
                else "BENT" if angle is not None
                else "UNKNOWN"
            ),
            "angle": angle,
            "side": side,
        })

        # Track recent hand movement in normalized image coordinates.
        wrist_x = float(hand_lm[0].x)
        wrist_y = float(hand_lm[0].y)

        self.history.append((now, wrist_x, wrist_y, shape, palm))

        cutoff = now - max(MOTION_WINDOW, FOLLOW_WINDOW)

        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

        recent = [
            item for item in self.history
            if item[0] >= now - MOTION_WINDOW
        ]

        vertical_motion = 0.0

        if len(recent) >= 3:
            # Positive means upward movement in the image.
            vertical_motion = (
                recent[0][2] - recent[-1][2]
            ) * HEIGHT

        candidate = "NONE"

        # Y-hand: stop/stand requires a straight arm.
        if (
            shape == "Y_HAND"
            and side is not None
            and pose is not None
            and straight
        ):
            candidate = "STOP_STAND"

        # POINT: investigate requires a straight arm.
        elif (
            shape == "POINT"
            and side is not None
            and pose is not None
            and straight
        ):
            candidate = "INVESTIGATE"

        # PEACE: follow requires a straight arm at the side.
        elif (
            shape == "PEACE"
            and side is not None
            and pose is not None
            and straight
            and arm_is_at_side(side, hand_lm, pose)
        ):
            tap_history = [
                item for item in self.history
                if item[0] >= now - FOLLOW_WINDOW
            ]

            if len(tap_history) >= 4:
                ys = [item[2] * HEIGHT for item in tap_history]

                if max(ys) - min(ys) >= FOLLOW_MIN_PIXELS:
                    candidate = "FOLLOW"

        # SIT and LAY_DOWN do not require a straight arm.
        elif shape == "OPEN":
            if abs(vertical_motion) >= MOTION_MIN_PIXELS:
                if palm == "UP" and vertical_motion > 0:
                    candidate = "SIT"
                elif palm == "DOWN" and vertical_motion < 0:
                    candidate = "LAY_DOWN"
                else:
                    candidate = "NEUTRAL"
            else:
                candidate = "NEUTRAL"

        result["candidate"] = candidate

        # Brief neutral gaps do not re-arm an already-issued command.
        if candidate in ("NONE", "NEUTRAL"):
            self.confirmations.clear()
            if self.neutral_since is None:
                self.neutral_since = now
            elif now - self.neutral_since >= COMMAND_REARM_TIME:
                self.last_issued_command = None
            result["command"] = candidate
            return result

        # Any recognized gesture interrupts the neutral re-arm timer.
        self.neutral_since = None
        self.confirmations.append(candidate)

        stable = (
            len(self.confirmations) == GESTURE_CONFIRM_FRAMES
            and all(item == candidate for item in self.confirmations)
        )

        if not stable:
            result["command"] = "CONFIRMING"
            return result

        if candidate == self.last_issued_command:
            result["command"] = "HELD"
            return result

        if now - self.last_command_time < COMMAND_COOLDOWN:
            result["command"] = "COOLDOWN"
            return result

        self.last_command_time = now
        self.last_issued_command = candidate
        result["command"] = candidate
        self.confirmations.clear()

        return result


# WRITE COMMAND FOR LATER ROBOT INTEGRATION
# ============================================================

def write_command(command):

    payload = {
        "command": command,
        "timestamp": time.time()
    }

    temporary_file = COMMAND_FILE + ".tmp"

    with open(temporary_file, "w") as f:
        json.dump(payload, f)

    os.replace(
        temporary_file,
        COMMAND_FILE
    )
# ============================================================
# DISPLAY HELPERS
# ============================================================

def draw_label(image, text, y, color=(255, 255, 255)):

    cv2.putText(
        image,
        text,
        (15, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA
    )


def draw_pose(image, pose):

    if pose is None:
        return

    height, width = image.shape[:2]

    connections = [
        ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"),
        ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"),
        ("left_shoulder", "right_shoulder"),
        ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"),
        ("left_hip", "right_hip"),
    ]

    for first, second in connections:

        a = pose.get(first)
        b = pose.get(second)

        if a is None or b is None:
            continue

        p1 = (
            int(a[0] * width),
            int(a[1] * height)
        )

        p2 = (
            int(b[0] * width),
            int(b[1] * height)
        )

        cv2.line(
            image,
            p1,
            p2,
            (0, 255, 0),
            3
        )

    for point in pose.values():

        if point is None:
            continue

        cv2.circle(
            image,
            (
                int(point[0] * width),
                int(point[1] * height)
            ),
            5,
            (0, 255, 255),
            -1
        )


def draw_hand(image, hand_lm):

    if hand_lm is None:
        return

    height, width = image.shape[:2]

    points = [
        (
            int(p.x * width),
            int(p.y * height)
        )
        for p in hand_lm
    ]

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ]

    for a, b in connections:

        cv2.line(
            image,
            points[a],
            points[b],
            (255, 255, 255),
            2
        )

    for point in points:

        cv2.circle(
            image,
            point,
            3,
            (0, 0, 255),
            -1
        )


# ============================================================
# MAIN
# ============================================================

def main():

    if not os.path.isfile(HAND_MODEL):
        raise FileNotFoundError(
            f"Missing hand model: {HAND_MODEL}"
        )

    if not os.path.isfile(POSE_MODEL):
        raise FileNotFoundError(
            f"Missing pose model: {POSE_MODEL}"
        )

    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_stream(
        rs.stream.color,
        WIDTH,
        HEIGHT,
        rs.format.bgr8,
        FPS
    )

    config.enable_stream(
        rs.stream.depth,
        WIDTH,
        HEIGHT,
        rs.format.z16,
        FPS
    )

    hand_detector = None
    pose_detector = None

    try:

        pipeline.start(config)

        hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=HAND_MODEL
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.45
        )

        pose_options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=POSE_MODEL
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.45,
            min_pose_presence_confidence=0.45,
            min_tracking_confidence=0.45
        )

        hand_detector = (
            vision.HandLandmarker.create_from_options(
                hand_options
            )
        )

        pose_detector = (
            vision.PoseLandmarker.create_from_options(
                pose_options
            )
        )

        interpreter = GestureInterpreter()

        start_time = time.monotonic()
        previous_timestamp_ms = -1

        print("Multimodal gesture detector started.")
        print("Go2 robot control is NOT connected.")
        print("Press Q or ESC in the camera window to exit.")

        while True:

            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()

            if not color_frame:
                continue

            image = np.asanyarray(
                color_frame.get_data()
            )

            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            # MediaPipe VIDEO mode requires increasing timestamps.
            timestamp_ms = max(
                timestamp_ms,
                previous_timestamp_ms + 1
            )

            previous_timestamp_ms = timestamp_ms

            hand_result = hand_detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            pose_result = pose_detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            hand_lm = (
                hand_result.hand_landmarks[0]
                if hand_result.hand_landmarks
                else None
            )

            pose = get_pose_points(
                pose_result.pose_landmarks
            )

            # CAMERA-ONLY FOLLOW TARGET BEARING
            # This publishes perception data only. It sends no robot commands.
            target_u = None
            target_source = None

            if pose is not None:
                shoulders = (
                    pose.get("left_shoulder"),
                    pose.get("right_shoulder")
                )

                hips = (
                    pose.get("left_hip"),
                    pose.get("right_hip")
                )

                if all(point is not None for point in shoulders):
                    target_u = (
                        (shoulders[0][0] + shoulders[1][0])
                        / 2.0
                    ) * WIDTH
                    target_source = "shoulders"

                elif all(point is not None for point in hips):
                    target_u = (
                        (hips[0][0] + hips[1][0])
                        / 2.0
                    ) * WIDTH
                    target_source = "hips"

            target_data = {
                "timestamp": time.monotonic(),
                "valid": target_u is not None,
                "center_u": target_u,
                "source": target_source,
                "bearing_deg": (
                    math.degrees(
                        math.atan((326.862 - target_u) / 608.521)
                    )
                    if target_u is not None
                    else None
                )
            }

            target_file = "/tmp/go2_camera_target.json"
            target_temp = target_file + ".tmp"

            with open(target_temp, "w") as f:
                json.dump(target_data, f)

            os.replace(target_temp, target_file)

            status = interpreter.update(
                hand_lm,
                pose,
                time.monotonic()
            )

            if isinstance(status, str):
                status = {
                    "shape": "UNKNOWN",
                    "palm": "UNKNOWN",
                    "arm": "UNKNOWN",
                    "candidate": status,
                    "command": status,
                    "angle": None,
                }

            # Write only recognized actionable commands.
            if status["command"] in (
                "INVESTIGATE",
                "STOP_STAND",
                "FOLLOW",
                "SIT",
                "LAY_DOWN",
            ):
                write_command(status["command"])
                print(
                    "Recognized command:",
                    status["command"]
                )

            display = image.copy()

            draw_pose(display, pose)
            draw_hand(display, hand_lm)

            angle = status["angle"]

            angle_text = (
                f"{angle:.0f} degrees"
                if angle is not None
                else "UNKNOWN"
            )

            draw_label(
                display,
                f"HAND: {status['shape']}",
                30
            )

            draw_label(
                display,
                f"PALM: {status['palm']}",
                60
            )

            arm_color = (
                (0, 255, 0)
                if status["arm"] == "STRAIGHT"
                else (0, 165, 255)
            )

            draw_label(
                display,
                f"ARM: {status['arm']} ({angle_text})",
                90,
                arm_color
            )

            draw_label(
                display,
                f"CANDIDATE: {status['candidate']}",
                120
            )

            draw_label(
                display,
                f"STATUS: {status['command']}",
                150
            )

            draw_label(
                display,
                "Q / ESC = QUIT",
                HEIGHT - 15
            )

            cv2.imshow(
                "Go2 Multimodal Gesture Detector V2",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    finally:

        try:
            pipeline.stop()
        except Exception:
            pass

        if hand_detector is not None:
            hand_detector.close()

        if pose_detector is not None:
            pose_detector.close()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
