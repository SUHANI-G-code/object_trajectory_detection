
import cv2
import numpy as np
from collections import deque

PREDICT_FRAMES = 90          # how far ahead to look
MIN_AREA, MAX_AREA = 80, 15000   # ignore tiny noise and huge things (like you)
MAX_JUMP = 200               # max pixels an object can move between frames
KERNEL = np.ones((5, 5), np.uint8)


class TrajectoryTracker:
    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=40,
                                                     detectShadows=False)
        self.points = deque(maxlen=15)   # recent (frame_no, x, y)
        self.trail = deque(maxlen=80)
        self.frame_no = 0
        self.missed = 0
        self.color_range = None          # None = motion mode
        self.hsv = None

    # ---------- detection ----------
    def detect(self, frame):
        blur = cv2.GaussianBlur(frame, (7, 7), 0)
        self.hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

        if self.color_range is None:
            mask = self.bg.apply(blur)
            mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]
        else:
            mask = cv2.inRange(self.hsv, *self.color_range)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
        mask = cv2.dilate(mask, KERNEL, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs = []
        for c in contours:
            if MIN_AREA < cv2.contourArea(c) < MAX_AREA:
                (x, y), r = cv2.minEnclosingCircle(c)
                blobs.append((x, y, r))
        if not blobs:
            return None, mask

        if self.points:   # already tracking: pick the blob closest to the last position
            _, lx, ly = self.points[-1]
            best = min(blobs, key=lambda b: (b[0] - lx) ** 2 + (b[1] - ly) ** 2)
            if np.hypot(best[0] - lx, best[1] - ly) > MAX_JUMP:
                return None, mask
            return best, mask
        return max(blobs, key=lambda b: b[2]), mask

    # ---------- prediction ----------
    def predict(self, height):
        """Return (future_points, landing_point or None)."""
        if len(self.points) < 5:
            return [], None
        t, x, y = np.array(self.points).T
        if np.hypot(x[-1] - x[0], y[-1] - y[0]) < 15:   # barely moving
            return [], None

        fit_x = np.polyfit(t, x, 1)   # sideways: constant speed
        fit_y = np.polyfit(t, y, 2)   # vertical: gravity makes a parabola
        ground = height - 5
        path, landing = [], None
        for i in range(1, PREDICT_FRAMES + 1):
            tt = t[-1] + i
            px, py = int(np.polyval(fit_x, tt)), int(np.polyval(fit_y, tt))
            if py >= ground:
                landing = (px, ground)
                break
            path.append((px, py))
        return path, landing

    # ---------- per frame ----------
    def process(self, frame):
        self.frame_no += 1
        blob, mask = self.detect(frame)

        if blob:
            x, y, r = blob
            self.missed = 0
            self.points.append((self.frame_no, x, y))
            self.trail.append((int(x), int(y)))
            cv2.circle(frame, (int(x), int(y)), int(r), (0, 255, 255), 2)
        else:
            self.missed += 1
            if self.missed > 8:       # object gone -> start fresh
                self.points.clear()
                self.trail.clear()

        # where it has been
        for i in range(1, len(self.trail)):
            cv2.line(frame, self.trail[i - 1], self.trail[i], (0, 255, 0), 2)

        # where it will go
        path, landing = self.predict(frame.shape[0])
        for p in path[::2]:
            cv2.circle(frame, p, 3, (0, 0, 255), -1)
        if landing:
            cv2.drawMarker(frame, landing, (255, 255, 0), cv2.MARKER_TILTED_CROSS, 25, 3)
            cv2.putText(frame, "landing", (landing[0] + 12, landing[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        mode = "motion" if self.color_range is None else "color"
        cv2.putText(frame, f"mode: {mode} | click object = color | m = motion | r = reset | q = quit",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return frame, mask

    def pick_color(self, x, y):
        if self.hsv is None:
            return
        patch = self.hsv[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4].reshape(-1, 3).mean(axis=0)
        low = np.clip(patch - [10, 70, 70], 0, 255).astype(np.uint8)
        high = np.clip(patch + [10, 70, 70], 0, [179, 255, 255]).astype(np.uint8)
        self.color_range = (low, high)
        self.points.clear()
        self.trail.clear()


def main():
    cap = cv2.VideoCapture(0)             # or a video path, e.g. "throw.mp4"
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    tracker = TrajectoryTracker()

    cv2.namedWindow("Trajectory")
    cv2.setMouseCallback("Trajectory", lambda e, x, y, f, p:
                         tracker.pick_color(x, y) if e == cv2.EVENT_LBUTTONDOWN else None)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame, mask = tracker.process(frame)
        cv2.imshow("Trajectory", frame)
        cv2.imshow("Mask", mask)          # the object should show up white here

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in (ord("r"), ord("m")):   # back to motion mode, relearn background
            tracker = TrajectoryTracker()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
