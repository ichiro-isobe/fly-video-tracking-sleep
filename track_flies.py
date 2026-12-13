#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
track_flies.py — position tracking of one or more flies per glass tube in infrared videos.

Used in: Isobe et al., "Male-male interaction-induced sleep in Drosophila melanogaster".

For each region of interest (ROI; one ROI = one glass tube) the script detects dark blobs
(flies) in every frame, assigns them to tracks with a constant-velocity prediction and the
Hungarian algorithm, and writes the horizontal (long-axis) position of each tracked fly to
a CSV file. Missing positions (e.g. when two flies overlap) are filled by linear
interpolation. When two flies in one tube contact or overlap, their identities can be
exchanged; the optional ID-correction list can be used to swap two tracks over a frame range.

The fly position is the centre of the smallest upright rectangle enclosing each blob.

Usage
-----
    python track_flies.py --folder path/to/videos [--ext "*.avi"]

A window opens on the first video for ROI selection:
    1. click two corners to draw an ROI (one tube);
    2. click inside the ROI once per fly in that tube;
    3. press Space to confirm the ROI and draw the next one;
    4. press q to finish and start the analysis.
The same ROIs are used for all videos in the folder.

Output (next to each video)
---------------------------
    <video>_result.csv        Frame, ROI_<r>_Fly_<f> (x position in pixels within the ROI)
    <video>_result_graph.png  position traces
(“_corrected” instead of “_result” when ID corrections are applied.)

The code was written with the assistance of a generative AI tool (Gemini, Google) and was
checked by the authors.
"""

import argparse
import glob
import os
from collections import OrderedDict

import cv2
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import distance as dist

# ==========================================
# Parameters (values used in the paper)
# ==========================================
MIN_AREA = 50            # minimum blob area (pixels) accepted as a fly
MAX_AREA = 500           # maximum blob area (pixels) accepted as a fly
DARKNESS_THRESHOLD = 30  # constant C of the adaptive threshold (lower = more sensitive)

# Optional manual ID corrections, applied after tracking. Example:
# ID_CORRECTIONS = [{'roi': 1, 'fly1': 0, 'fly2': 1, 'start': 1200, 'end': 5400}]
ID_CORRECTIONS = []
# ==========================================


class PredictiveTracker:
    """Track a fixed number of flies using position + velocity prediction."""

    def __init__(self, target_count):
        self.target_count = target_count
        self.tracks = OrderedDict()      # {id: (x, y)}
        self.velocities = OrderedDict()  # {id: (vx, vy)}
        self.nextID = 0
        for i in range(target_count):
            self.velocities[i] = (0, 0)

    def update(self, rects):
        inputCentroids = []
        for (startX, startY, endX, endY) in rects:
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            inputCentroids.append((cX, cY))
        inputCentroids = np.array(inputCentroids)

        # Initialisation: register flies until the expected number is reached
        if len(self.tracks) < self.target_count:
            for i in range(len(inputCentroids)):
                if len(self.tracks) < self.target_count:
                    self.tracks[self.nextID] = inputCentroids[i]
                    self.velocities[self.nextID] = (0, 0)
                    self.nextID += 1
            return self.tracks

        objectIDs = list(self.tracks.keys())

        # Prediction step: next position = current position + velocity
        predicted_centroids = []
        for oid in objectIDs:
            pos = self.tracks[oid]
            vel = self.velocities[oid]
            if np.isnan(pos[0]):
                predicted_centroids.append((-1000, -1000))
            else:
                predicted_centroids.append((pos[0] + vel[0], pos[1] + vel[1]))

        if len(inputCentroids) == 0:
            for oid in objectIDs:
                self.tracks[oid] = (np.nan, np.nan)
                self.velocities[oid] = (0, 0)
            return self.tracks

        # Assignment of detections to tracks (Hungarian algorithm on distances)
        D = dist.cdist(np.array(predicted_centroids), inputCentroids)
        rows, cols = linear_sum_assignment(D)
        used_rows = set(rows)

        for (row, col) in zip(rows, cols):
            oid = objectIDs[row]
            new_pos = inputCentroids[col]
            old_pos = self.tracks[oid]
            if np.isnan(old_pos[0]):
                new_vel = (0, 0)
            else:
                new_vel = (new_pos[0] - old_pos[0], new_pos[1] - old_pos[1])
            self.tracks[oid] = new_pos
            self.velocities[oid] = new_vel

        # Tracks without a detection in this frame (e.g. overlapping flies)
        for row in range(len(objectIDs)):
            if row not in used_rows:
                oid = objectIDs[row]
                self.tracks[oid] = (np.nan, np.nan)
                self.velocities[oid] = (0, 0)

        return self.tracks


def normalize_brightness(img, target_mean=128):
    mean = np.mean(img)
    if mean == 0:
        return img
    return cv2.convertScaleAbs(img, alpha=target_mean / mean, beta=0)


class ROISelector:
    def __init__(self):
        self.rois = []
        self.fly_counts = []
        self.current_roi = None
        self.selecting = False
        self.start_point = None
        self.click_count = 0

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if not self.selecting:
                self.start_point = (x, y)
                self.selecting = True
            else:
                x1, y1 = self.start_point
                rx, ry = min(x1, x), min(y1, y)
                rw, rh = abs(x - x1), abs(y - y1)
                if rw > 10 and rh > 10:
                    self.current_roi = (rx, ry, rw, rh)
                    self.click_count = 0
                    print(f"\nROI {len(self.rois) + 1} selected: click inside it once per fly")
                self.selecting = False
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.selecting and self.start_point:
                param['preview_point'] = (x, y)

        if event == cv2.EVENT_LBUTTONDOWN and self.current_roi:
            rx, ry, rw, rh = self.current_roi
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                self.click_count += 1
                print(f"  fly {self.click_count} set")


def select_multiple_rois_gui(video_path):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if not ret:
        cap.release()
        return [], []

    selector = ROISelector()
    param = {'frame': frame.copy(), 'preview_point': None}
    window_name = "ROI Selection"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, selector.mouse_callback, param)

    print("\n" + "=" * 70)
    print("ROI selection")
    print("1. Click two corners to draw an ROI (one tube)")
    print("2. Click inside the ROI once per fly")
    print("3. Space: confirm this ROI and draw the next one")
    print("4. q: finish and start the analysis")
    print("=" * 70)

    while True:
        display_frame = frame.copy()
        for i, (x, y, w, h) in enumerate(selector.rois):
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(display_frame, f"ROI {i + 1}: {selector.fly_counts[i]} flies",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if selector.current_roi:
            rx, ry, rw, rh = selector.current_roi
            cv2.rectangle(display_frame, (rx, ry), (rx + rw, ry + rh), (255, 255, 0), 2)
            cv2.putText(display_frame, f"Flies: {selector.click_count}",
                        (rx, ry - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            for i in range(selector.click_count):
                cx = rx + (rw // (selector.click_count + 1)) * (i + 1)
                cv2.circle(display_frame, (cx, ry + rh // 2), 5, (0, 0, 255), -1)
        if selector.selecting and selector.start_point and param['preview_point']:
            cv2.rectangle(display_frame, selector.start_point, param['preview_point'], (0, 165, 255), 2)

        cv2.imshow(window_name, display_frame)
        key = cv2.waitKey(10) & 0xFF
        if key == ord(' '):
            if selector.current_roi and selector.click_count > 0:
                selector.rois.append(selector.current_roi)
                selector.fly_counts.append(selector.click_count)
                print(f"ROI {len(selector.rois)} confirmed: {selector.click_count} flies")
                selector.current_roi = None
                selector.click_count = 0
            else:
                print("Draw an ROI and set the number of flies first")
        elif key == ord('q'):
            if selector.current_roi and selector.click_count > 0:
                selector.rois.append(selector.current_roi)
                selector.fly_counts.append(selector.click_count)
            break

    cv2.destroyAllWindows()
    cap.release()
    return selector.rois, selector.fly_counts


def apply_id_corrections(df, corrections):
    """Swap two tracks of one ROI over a frame range."""
    if not corrections:
        return df
    df_corrected = df.copy()
    print("\nApplying ID corrections...")
    for i, corr in enumerate(corrections, 1):
        col1 = f"ROI_{corr['roi']}_Fly_{corr['fly1']}"
        col2 = f"ROI_{corr['roi']}_Fly_{corr['fly2']}"
        if col1 not in df_corrected.columns or col2 not in df_corrected.columns:
            continue
        mask = (df_corrected['Frame'] >= corr['start']) & (df_corrected['Frame'] <= corr['end'])
        temp = df_corrected.loc[mask, col1].copy()
        df_corrected.loc[mask, col1] = df_corrected.loc[mask, col2]
        df_corrected.loc[mask, col2] = temp
        print(f"  {i}. ROI{corr['roi']} Fly{corr['fly1']} <-> Fly{corr['fly2']} "
              f"(frames {corr['start']}-{corr['end']})")
    return df_corrected


def create_graph_from_df(df, output_path, rois, fps=30.0):
    data_cols = [c for c in df.columns if c.startswith("ROI_")]
    roi_nums = sorted(set(int(c.split('_')[1]) for c in data_cols))
    if not roi_nums:
        return
    fig, axes = plt.subplots(len(roi_nums), 1, figsize=(12, 4 * len(roi_nums)), squeeze=False)
    time_axis = df["Frame"] / (fps * 60)
    for i, roi_num in enumerate(roi_nums):
        ax = axes[i, 0]
        target_cols = [c for c in data_cols if c.startswith(f"ROI_{roi_num}_")]
        roi_width = rois[roi_num - 1][2] if roi_num <= len(rois) else 1
        for col in sorted(target_cols):
            ax.plot(time_axis, (df[col] / roi_width) * 10, label=f'Fly {col.split("_")[-1]}', linewidth=1.5)
        ax.set_title(f"ROI {roi_num} - fly tracking")
        ax.set_ylabel("Position (0-10)")
        ax.set_xlabel("Time (min)")
        ax.set_ylim(0, 10)
        ax.set_yticks(range(0, 11, 2))
        ax.xaxis.set_major_locator(ticker.MultipleLocator(30))
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def process_video(video_file, rois, fly_counts, show=True):
    print(f"\nAnalyzing: {os.path.basename(video_file)}")
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    trackers = [PredictiveTracker(target_count=count) for count in fly_counts]
    all_frames_data = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        current_frame_data = {"Frame": frame_count}
        gray_full = normalize_brightness(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

        for i, (rx, ry, rw, rh) in enumerate(rois):
            roi_gray = gray_full[ry:ry + rh, rx:rx + rw]
            roi_gray_blur = cv2.GaussianBlur(roi_gray, (5, 5), 0)
            thresh = cv2.adaptiveThreshold(roi_gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                           cv2.THRESH_BINARY_INV, blockSize=31, C=DARKNESS_THRESHOLD)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
            contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            rects = []
            for c in contours:
                if MIN_AREA < cv2.contourArea(c) < MAX_AREA:
                    (x, y, w, h) = cv2.boundingRect(c)
                    rects.append((x, y, x + w, y + h))

            objects = trackers[i].update(rects)
            for fly_id, centroid in objects.items():
                col_name = f"ROI_{i + 1}_Fly_{fly_id}"
                if np.isnan(centroid[0]):
                    current_frame_data[col_name] = np.nan
                else:
                    current_frame_data[col_name] = centroid[0]   # position along the tube axis
                    if show:
                        gx, gy = int(centroid[0] + rx), int(centroid[1] + ry)
                        cv2.circle(frame, (gx, gy), 3, (0, 255, 0), -1)
                        vel = trackers[i].velocities[fly_id]
                        if vel != (0, 0):
                            cv2.line(frame, (gx, gy), (gx + int(vel[0] * 3), gy + int(vel[1] * 3)), (0, 0, 255), 1)
            if show:
                cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (255, 0, 0), 2)
                cv2.putText(frame, f"ROI{i + 1}", (rx, ry - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        all_frames_data.append(current_frame_data)
        if show:
            cv2.imshow("Processing... (press q to skip)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()

    df = pd.DataFrame(all_frames_data)
    data_cols = [c for c in df.columns if c != "Frame"]
    if not data_cols:
        print("No flies detected.")
        return None

    cols = sorted(data_cols, key=lambda x: (int(x.split('_')[1]), int(x.split('_')[3])))
    df = df[["Frame"] + cols]
    # Missing positions (e.g. overlapping flies) are filled by linear interpolation
    df_interpolated = df.interpolate(method='linear', limit_direction='both').ffill().bfill()

    if ID_CORRECTIONS:
        df_out, suffix = apply_id_corrections(df_interpolated, ID_CORRECTIONS), "_corrected"
    else:
        df_out, suffix = df_interpolated, "_result"

    csv_filename = os.path.splitext(video_file)[0] + suffix + ".csv"
    df_out.to_csv(csv_filename, index=False, encoding='utf-8-sig')
    print(f"Saved: {os.path.basename(csv_filename)}")
    graph_filename = os.path.splitext(video_file)[0] + suffix + "_graph.png"
    create_graph_from_df(df_out, graph_filename, rois, fps)
    print(f"Saved: {os.path.basename(graph_filename)}")
    return csv_filename


def main():
    parser = argparse.ArgumentParser(description="Track flies in glass tubes from video files.")
    parser.add_argument("--folder", required=True, help="folder containing the video files")
    parser.add_argument("--ext", default="*.avi", help='video file pattern (default: "*.avi")')
    parser.add_argument("--no-display", action="store_true",
                        help="do not show the tracking window during analysis (ROI selection still uses a window)")
    args = parser.parse_args()

    video_files = sorted(glob.glob(os.path.join(args.folder, args.ext)))
    if not video_files:
        print(f"No video files found in: {args.folder}")
        return
    print(f"\n{len(video_files)} video file(s) found")

    rois, fly_counts = select_multiple_rois_gui(video_files[0])
    if not rois:
        return

    for video_file in video_files:
        try:
            process_video(video_file, rois, fly_counts, show=not args.no_display)
        except Exception as e:  # keep going with the remaining videos
            import traceback
            print(f"Error in {video_file}: {e}")
            traceback.print_exc()

    cv2.destroyAllWindows()
    print("\nDone.")


if __name__ == "__main__":
    main()
