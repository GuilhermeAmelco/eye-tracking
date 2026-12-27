import cv2 as cv
import math
import time
import numpy as np
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode as RunningMode

# Stage 1: 3x3 grid (keep head still)
POINTS_TO_DRAW = [
    (0.05, 0.05), (0.50, 0.05), (0.95, 0.05),
    (0.05, 0.50), (0.50, 0.50), (0.95, 0.50),
    (0.05, 0.95), (0.50, 0.95), (0.95, 0.95),
]

WINDOW_NAME = "Eye Tracking"

WAIT_SECONDS = 1.5
SAMPLE_SECONDS = 1.6
HEAD_WAIT_SECONDS = 2.0
HEAD_SAMPLE_SECONDS = 5.0
BLINK_THRESHOLD = 0.4


class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def _alpha(self, cutoff, dt):
        r = 2.0 * math.pi * cutoff * dt
        return r / (r + 1.0)

    def __call__(self, x, t):
        if self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x
        dt = t - self.t_prev
        if dt <= 0:
            return self.x_prev
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


def main():
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="face_landmarker.task"),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )

    capture = cv.VideoCapture(0)

    # Modes: "gaze_cal" -> "head_cal" -> "track"
    state = {
        "mode": "gaze_cal",
        "point_index": 0,
        "phase_start": time.monotonic(),
        "samples": [],
        "cal_gaze": [],
        "cal_targets": [],
        "cal_heads": [],
        "gaze_wx": None,
        "gaze_wy": None,
        "base_head": None,
        "head_samples": [],
        "head_errors_x": [],
        "head_errors_y": [],
        "head_wx": None,
        "head_wy": None,
        "filter_x": OneEuroFilter(min_cutoff=1.0, beta=0.05),
        "filter_y": OneEuroFilter(min_cutoff=1.0, beta=0.05),
    }

    with FaceLandmarker.create_from_options(options) as landmarker:
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                break

            now = time.monotonic()
            timestamp_ms = int(now * 1000)

            frame = cv.flip(frame, 1)
            rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
            result = landmarker.detect_for_video(image=mp_image, timestamp_ms=timestamp_ms)

            is_blinking = check_blink(result.face_blendshapes)
            data = extract_data(result.face_landmarks) if not is_blinking else None

            if state["mode"] == "gaze_cal":
                handle_gaze_cal(frame, now, state, data, is_blinking)
            elif state["mode"] == "head_cal":
                handle_head_cal(frame, now, state, data, is_blinking)
            else:
                handle_tracking(frame, now, state, data)

            cv.imshow(WINDOW_NAME, frame)

            key = cv.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                state["mode"] = "gaze_cal"
                state["point_index"] = 0
                state["phase_start"] = time.monotonic()
                state["samples"].clear()
                state["cal_gaze"].clear()
                state["cal_targets"].clear()
                state["cal_heads"].clear()
                state["head_samples"].clear()
                state["head_errors_x"].clear()
                state["head_errors_y"].clear()
                state["gaze_wx"] = state["gaze_wy"] = None
                state["head_wx"] = state["head_wy"] = None
                state["base_head"] = None
                state["filter_x"] = OneEuroFilter(min_cutoff=1.0, beta=0.05)
                state["filter_y"] = OneEuroFilter(min_cutoff=1.0, beta=0.05)

    capture.release()
    cv.destroyAllWindows()


def handle_gaze_cal(frame, now, state, data, is_blinking):
    height, width = frame.shape[:2]
    idx = state["point_index"]
    norm_px, norm_py = POINTS_TO_DRAW[idx]
    draw_pt = (int(norm_px * width), int(norm_py * height))
    elapsed = now - state["phase_start"]

    cv.putText(
        frame,
        f"Stage 1 ({idx + 1}/{len(POINTS_TO_DRAW)}): Keep head STILL",
        (20, 35),
        cv.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    if elapsed < WAIT_SECONDS:
        cv.circle(frame, draw_pt, 10, (255, 0, 0), -1)
    elif elapsed < WAIT_SECONDS + SAMPLE_SECONDS:
        color = (0, 255, 0) if not is_blinking else (0, 255, 255)
        cv.circle(frame, draw_pt, 10, color, -1)
        if data is not None:
            state["samples"].append(data)
    else:
        if len(state["samples"]) >= 3:
            trim = int(len(state["samples"]) * 0.2)
            trimmed = state["samples"][trim:] if len(state["samples"]) - trim >= 1 else state["samples"]
            gaze_med = np.median([s[0] for s in trimmed], axis=0)
            head_med = np.median([s[1] for s in trimmed], axis=0)
            state["cal_gaze"].append(gaze_med)
            state["cal_heads"].append(head_med)
            state["cal_targets"].append((norm_px, norm_py))

        state["samples"].clear()
        state["point_index"] += 1
        state["phase_start"] = now

        if state["point_index"] == len(POINTS_TO_DRAW):
            state["gaze_wx"], state["gaze_wy"] = fit_ridge(
                state["cal_gaze"], state["cal_targets"], lam=1e-4
            )
            if state["cal_heads"]:
                state["base_head"] = np.median(np.array(state["cal_heads"]), axis=0)
            state["mode"] = "head_cal"
            state["phase_start"] = now


def handle_head_cal(frame, now, state, data, is_blinking):
    if state["gaze_wx"] is None or state["base_head"] is None:
        state["mode"] = "track"
        return

    height, width = frame.shape[:2]
    center_pt = (width // 2, height // 2)
    elapsed = now - state["phase_start"]

    cv.putText(
        frame,
        "Stage 2: Stare at CENTER, move head gently",
        (20, 35),
        cv.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    if elapsed < HEAD_WAIT_SECONDS:
        cv.circle(frame, center_pt, 12, (255, 0, 0), -1)
    elif elapsed < HEAD_WAIT_SECONDS + HEAD_SAMPLE_SECONDS:
        color = (0, 255, 0) if not is_blinking else (0, 255, 255)
        cv.circle(frame, center_pt, 12, color, -1)
        if data is not None:
            gaze_feat, head_feat = data
            pred_x = float(np.dot(gaze_feat, state["gaze_wx"]))
            pred_y = float(np.dot(gaze_feat, state["gaze_wy"]))
            head_delta = head_feat - state["base_head"]
            state["head_samples"].append(head_delta)
            state["head_errors_x"].append(0.5 - pred_x)
            state["head_errors_y"].append(0.5 - pred_y)
    else:
        if len(state["head_samples"]) >= 10:
            state["head_wx"], state["head_wy"] = fit_ridge_1d(
                state["head_samples"],
                state["head_errors_x"],
                state["head_errors_y"],
                lam=1e-2,
            )
        state["mode"] = "track"


def handle_tracking(frame, now, state, data):
    if state["gaze_wx"] is None:
        cv.putText(
            frame,
            "Calibration failed. Press 'r' to retry.",
            (20, 35),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )
        return

    height, width = frame.shape[:2]

    if data is not None:
        gaze_feat, head_feat = data
        pred_x = float(np.dot(gaze_feat, state["gaze_wx"]))
        pred_y = float(np.dot(gaze_feat, state["gaze_wy"]))

        if state["head_wx"] is not None and state["base_head"] is not None:
            head_delta = head_feat - state["base_head"]
            pred_x += float(np.dot(head_delta, state["head_wx"]))
            pred_y += float(np.dot(head_delta, state["head_wy"]))

        raw_x = max(0.0, min(1.0, pred_x))
        raw_y = max(0.0, min(1.0, pred_y))

        smooth_x = state["filter_x"](raw_x, now)
        smooth_y = state["filter_y"](raw_y, now)

        cv.circle(frame, (int(smooth_x * width), int(smooth_y * height)), 8, (0, 0, 255), -1)


def fit_ridge(features, targets, lam=1e-4):
    if len(features) < 6:
        return None, None
    X = np.array(features, dtype=float)
    y_x = np.array([t[0] for t in targets], dtype=float)
    y_y = np.array([t[1] for t in targets], dtype=float)
    return _solve_ridge(X, y_x, lam), _solve_ridge(X, y_y, lam)


def fit_ridge_1d(features, err_x, err_y, lam=1e-2):
    X = np.array(features, dtype=float)
    return _solve_ridge(X, np.array(err_x, dtype=float), lam), _solve_ridge(X, np.array(err_y, dtype=float), lam)


def _solve_ridge(X, y, lam):
    reg = lam * np.eye(X.shape[1])
    reg[-1, -1] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def check_blink(face_blendshapes) -> bool:
    if not face_blendshapes:
        return False
    bs = {c.category_name: c.score for c in face_blendshapes[0]}
    return bs.get("eyeBlinkLeft", 0.0) > BLINK_THRESHOLD or bs.get("eyeBlinkRight", 0.0) > BLINK_THRESHOLD


def extract_data(face_landmarks):
    if not face_landmarks:
        return None
    marks = face_landmarks[0]

    lx, ly = project_iris(marks[468], marks[33], marks[133])
    rx, ry = project_iris(marks[473], marks[362], marks[263])
    gx = (lx + rx) / 2.0
    gy = (ly + ry) / 2.0
    gaze_feat = np.array([gx, gy, gx * gx, gx * gy, gy * gy, 1.0], dtype=float)

    nose = marks[1]
    left_face = marks[234]
    right_face = marks[454]
    forehead = marks[10]
    chin = marks[152]

    face_w = math.hypot(right_face.x - left_face.x, right_face.y - left_face.y) or 1e-6
    face_h = math.hypot(chin.x - forehead.x, chin.y - forehead.y) or 1e-6
    mid_face_x = (left_face.x + right_face.x) / 2.0
    mid_face_y = (forehead.y + chin.y) / 2.0

    yaw = (nose.x - mid_face_x) / face_w
    pitch = (nose.y - mid_face_y) / face_h
    head_feat = np.array([nose.x, nose.y, face_w, yaw, pitch], dtype=float)

    return gaze_feat, head_feat


def project_iris(iris, outer, inner):
    vx = inner.x - outer.x
    vy = inner.y - outer.y
    length = math.hypot(vx, vy) or 1e-6
    ux, uy = vx / length, vy / length

    dx = iris.x - outer.x
    dy = iris.y - outer.y

    proj_x = (dx * ux + dy * uy) / length
    proj_y = (dx * (-uy) + dy * ux) / length
    return proj_x, proj_y


if __name__ == "__main__":
    main()