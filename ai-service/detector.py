import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    AGGRESSION_CONFIDENCE_THRESHOLD,
    COLLAPSE_CONFIRM_SECONDS,
    INFERENCE_SIZE,
    MODEL_CONFIDENCE_THRESHOLD,
    MODEL_DEVICE,
)
from privacy_shield import SanitizedFrameSnapshot


@dataclass
class TrackHistory:
    centers: Deque[Tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=25))
    heights: Deque[float] = field(default_factory=lambda: deque(maxlen=25))
    wrists: Deque[Tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=20))
    was_standing: bool = False
    fallen_since: Optional[float] = None
    collapse_alerted: bool = False
    chest_clutch_since: Optional[float] = None
    chest_clutch_alerted: bool = False


class HerShieldDetector:
    def __init__(self) -> None:
        self.device = "cpu"
        self.gpu_name: Optional[str] = None
        self.model = None
        self.model_error: Optional[str] = None
        self.tracks: Dict[int, TrackHistory] = {}
        self.aggression_streak: int = 0
        self.last_aggression_alert_at: float = 0.0
        self.active_collapse_timer: Dict[str, Any] = {
            "active": False,
            "trackId": None,
            "elapsedSeconds": 0.0,
            "remainingSeconds": COLLAPSE_CONFIRM_SECONDS,
            "requiredSeconds": COLLAPSE_CONFIRM_SECONDS,
        }
        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from ultralytics import YOLO

            if MODEL_DEVICE == "cpu":
                self.device = "cpu"
            elif torch.cuda.is_available():
                self.device = "0"
                self.gpu_name = torch.cuda.get_device_name(0)
            else:
                self.device = "cpu"

            # Single lightweight pose+person model avoids loading multiple heavy models
            self.model = YOLO("yolo11n-pose.pt")
            # Pre-warm CUDA/CPU inference kernels so first live webcam frame is instant
            warmup_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            self.model.predict(
                warmup_frame,
                imgsz=INFERENCE_SIZE,
                device=self.device,
                verbose=False,
            )
            self.model_error = None
        except Exception as exc:
            self.model = None
            self.model_error = f"Model load error: {exc}"

    def reset_state(self) -> None:
        self.tracks.clear()
        self.aggression_streak = 0
        self.active_collapse_timer = {
            "active": False,
            "trackId": None,
            "elapsedSeconds": 0.0,
            "remainingSeconds": COLLAPSE_CONFIRM_SECONDS,
            "requiredSeconds": COLLAPSE_CONFIRM_SECONDS,
        }

    def process_frame(
        self,
        frame: np.ndarray,
        aggression_threshold: Optional[float] = None,
        collapse_confirm_seconds: Optional[float] = None,
    ) -> Tuple[np.ndarray, SanitizedFrameSnapshot, List[Dict[str, Any]]]:
        """
        Runs YOLO11n-pose + ByteTrack on a frame, draws operator overlays,
        evaluates aggression/collapse/chest-clutching heuristics, and returns
        (annotated_operator_frame, sanitized_snapshot, triggered_events).
        """
        now = time.time()
        h_img, w_img = frame.shape[:2]
        annotated = frame.copy()
        agg_thresh = aggression_threshold or AGGRESSION_CONFIDENCE_THRESHOLD
        collapse_req = collapse_confirm_seconds or COLLAPSE_CONFIRM_SECONDS

        if self.model is None:
            cv2.putText(
                annotated,
                self.model_error or "AI Model unavailable",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (168, 70, 217),
                2,
            )
            return (
                annotated,
                SanitizedFrameSnapshot(timestamp=now, width=w_img, height=h_img, label="Model unavailable"),
                [],
            )

        try:
            results = self.model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=MODEL_CONFIDENCE_THRESHOLD,
                imgsz=INFERENCE_SIZE,
                device=self.device,
                verbose=False,
            )
        except RuntimeError as exc:
            # Graceful CUDA OOM or device fallback to CPU
            if "cuda" in str(exc).lower() and self.device != "cpu":
                self.device = "cpu"
                self.gpu_name = None
                results = self.model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    conf=MODEL_CONFIDENCE_THRESHOLD,
                    imgsz=INFERENCE_SIZE,
                    device="cpu",
                    verbose=False,
                )
            else:
                raise

        boxes_out: List[Dict[str, Any]] = []
        keypoints_out: List[List[List[float]]] = []
        events: List[Dict[str, Any]] = []
        person_states: List[Dict[str, Any]] = []

        r = results[0]
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy_arr = r.boxes.xyxy.cpu().numpy()
            ids_arr = (
                r.boxes.id.int().cpu().tolist()
                if r.boxes.id is not None
                else list(range(1, len(xyxy_arr) + 1))
            )
            kps_arr = (
                r.keypoints.data.cpu().numpy()
                if r.keypoints is not None and r.keypoints.data is not None
                else None
            )

            for i, box in enumerate(xyxy_arr):
                x1, y1, x2, y2 = [float(v) for v in box[:4]]
                tid = int(ids_arr[i])
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                aspect = bw / bh

                hist = self.tracks.setdefault(tid, TrackHistory())
                hist.centers.append((cx, cy, now))
                hist.heights.append(bh)

                kps_list: List[List[float]] = []
                wrist_speed = 0.0
                chest_clutch = False
                pose_horizontal = False

                if kps_arr is not None and i < len(kps_arr):
                    kps = kps_arr[i]
                    kps_list = [[float(kp[0]), float(kp[1]), float(kp[2])] for kp in kps]
                    keypoints_out.append(kps_list)

                    # Draw skeleton on operator view
                    for kp in kps_list:
                        if kp[2] > 0.3:
                            cv2.circle(annotated, (int(kp[0]), int(kp[1])), 3, (228, 163, 190), -1)

                    # Track active wrist velocity (9=left wrist, 10=right wrist)
                    best_wrist = None
                    for w_idx in (9, 10):
                        if w_idx < len(kps_list) and kps_list[w_idx][2] > 0.35:
                            best_wrist = (kps_list[w_idx][0], kps_list[w_idx][1])
                            break
                    if best_wrist is not None:
                        if hist.wrists:
                            px, py, pt = hist.wrists[-1]
                            dt = max(0.03, now - pt)
                            wrist_speed = math.hypot(best_wrist[0] - px, best_wrist[1] - py) / (dt * max(40.0, bh))
                        hist.wrists.append((best_wrist[0], best_wrist[1], now))

                    # Pose horizontal check (shoulders 5,6 vs hips 11,12 vs ankles 15,16)
                    if len(kps_list) >= 17:
                        ls, rs = kps_list[5], kps_list[6]
                        lh, rh = kps_list[11], kps_list[12]
                        if ls[2] > 0.3 and rs[2] > 0.3 and lh[2] > 0.3 and rh[2] > 0.3:
                            sh_x, sh_y = (ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0
                            hp_x, hp_y = (lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0
                            torso_dx = abs(sh_x - hp_x)
                            torso_dy = abs(sh_y - hp_y)
                            if torso_dx > torso_dy * 1.15:
                                pose_horizontal = True

                            # Experimental chest-clutching gesture (never medical diagnosis)
                            sh_w = max(20.0, math.hypot(ls[0] - rs[0], ls[1] - rs[1]))
                            chest_x, chest_y = sh_x, sh_y + 0.25 * torso_dy
                            lw, rw = kps_list[9], kps_list[10]
                            near_chest = any(
                                w[2] > 0.35 and math.hypot(w[0] - chest_x, w[1] - chest_y) < sh_w * 0.65
                                for w in (lw, rw)
                            )
                            if near_chest and torso_dy > 10:
                                if hist.chest_clutch_since is None:
                                    hist.chest_clutch_since = now
                                elif now - hist.chest_clutch_since >= 1.8 and not hist.chest_clutch_alerted:
                                    chest_clutch = True
                            else:
                                hist.chest_clutch_since = None
                                hist.chest_clutch_alerted = False

                # Standing vs fallen state logic
                is_upright = aspect < 0.85 and not pose_horizontal
                is_fallen = (aspect >= 1.05 or pose_horizontal) and (cy > h_img * 0.35)

                if is_upright:
                    hist.was_standing = True
                    # Reset timer immediately if person recovers!
                    if hist.fallen_since is not None:
                        hist.fallen_since = None
                        hist.collapse_alerted = False
                elif is_fallen and hist.was_standing:
                    if hist.fallen_since is None:
                        hist.fallen_since = now
                    elapsed = now - hist.fallen_since
                    remaining = max(0.0, collapse_req - elapsed)
                    self.active_collapse_timer = {
                        "active": True,
                        "trackId": tid,
                        "elapsedSeconds": round(elapsed, 1),
                        "remainingSeconds": round(remaining, 1),
                        "requiredSeconds": collapse_req,
                    }
                    cv2.putText(
                        annotated,
                        f"COLLAPSE CHECK: {elapsed:.1f}s / {collapse_req:.0f}s",
                        (int(x1), max(24, int(y1) - 24)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 190, 255),
                        2,
                    )
                    if elapsed >= collapse_req and not hist.collapse_alerted:
                        hist.collapse_alerted = True
                        events.append(
                            {
                                "incidentType": "suspected_collapse",
                                "incidentConfidence": 78,
                                "confidenceType": "heuristic",
                                "confirmationStatus": "auto_confirmed",
                                "detectionExplanation": (
                                    f"Tracked person #{tid} transitioned from upright posture to horizontal/ground "
                                    f"level and remained fallen for {elapsed:.1f}s (>= {collapse_req:.0f}s confirmation window). "
                                    "Requires human verification; not a medical diagnosis."
                                ),
                            }
                        )

                if chest_clutch:
                    hist.chest_clutch_alerted = True
                    events.append(
                        {
                            "incidentType": "chest_clutching_warning",
                            "incidentConfidence": 48,
                            "confidenceType": "heuristic",
                            "confirmationStatus": "pending_timer",
                            "detectionExplanation": (
                                f"Experimental warning: Tracked person #{tid} held wrist near chest region for >=1.8s. "
                                "Pre-collapse indicator only; never diagnoses a cardiac or medical condition."
                            ),
                        }
                    )

                body_speed = 0.0
                if len(hist.centers) >= 2:
                    px, py, pt = hist.centers[-2]
                    dt = max(0.03, now - pt)
                    body_speed = math.hypot(cx - px, cy - py) / (dt * max(40.0, bh))

                person_states.append(
                    {
                        "trackId": tid,
                        "cx": cx,
                        "cy": cy,
                        "bh": bh,
                        "bodySpeed": body_speed,
                        "wristSpeed": wrist_speed,
                    }
                )
                boxes_out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "trackId": tid})

                color = (168, 70, 217) if not is_fallen else (0, 165, 255)
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(
                    annotated,
                    f"Person #{tid}",
                    (int(x1), max(16, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (248, 245, 250),
                    1,
                    cv2.LINE_AA,
                )

        # Reset collapse overlay if no person currently in fallen timer
        if not any(
            t.fallen_since is not None and not t.collapse_alerted
            for t in self.tracks.values()
        ):
            self.active_collapse_timer = {
                "active": False,
                "trackId": None,
                "elapsedSeconds": 0.0,
                "remainingSeconds": collapse_req,
                "requiredSeconds": collapse_req,
            }

        # Physical aggression / fight heuristic across pairs of tracked people
        pair_score = 0.0
        pair_reason = ""
        if len(person_states) >= 2:
            for a_idx in range(len(person_states)):
                for b_idx in range(a_idx + 1, len(person_states)):
                    pa = person_states[a_idx]
                    pb = person_states[b_idx]
                    avg_h = max(40.0, (pa["bh"] + pb["bh"]) / 2.0)
                    norm_dist = math.hypot(pa["cx"] - pb["cx"], pa["cy"] - pb["cy"]) / avg_h
                    combined_motion = max(pa["wristSpeed"], pb["wristSpeed"]) * 0.65 + (
                        pa["bodySpeed"] + pb["bodySpeed"]
                    ) * 0.35

                    if norm_dist < 1.35:
                        proximity_factor = max(0.0, (1.35 - norm_dist) / 1.35)
                        motion_factor = min(1.0, combined_motion / 2.6)
                        score = 0.45 * proximity_factor + 0.55 * motion_factor
                        if score > pair_score:
                            pair_score = score
                            pair_reason = (
                                f"Heuristic signal: Persons #{pa['trackId']} & #{pb['trackId']} within "
                                f"{norm_dist:.2f} body-heights with elevated limb/body velocity ({combined_motion:.2f}x)."
                            )

        if pair_score >= agg_thresh:
            self.aggression_streak += 1
        else:
            self.aggression_streak = max(0, self.aggression_streak - 1)

        if self.aggression_streak >= 4 and (now - self.last_aggression_alert_at) > 12.0:
            self.last_aggression_alert_at = now
            self.aggression_streak = 0
            conf_pct = min(89, max(55, int(pair_score * 100)))
            events.append(
                {
                    "incidentType": "potential_aggression",
                    "incidentConfidence": conf_pct,
                    "confidenceType": "heuristic",
                    "confirmationStatus": "pending_timer",
                    "detectionExplanation": (
                        f"{pair_reason} Heuristic indicator across sustained frames — not proof of a crime."
                    ),
                }
            )

        label = (
            events[0]["incidentType"].replace("_", " ").title()
            if events
            else f"Tracking {len(person_states)} person(s)"
        )
        snapshot = SanitizedFrameSnapshot(
            timestamp=now,
            width=w_img,
            height=h_img,
            boxes=boxes_out,
            keypoints_list=keypoints_out,
            label=label,
        )
        return annotated, snapshot, events
