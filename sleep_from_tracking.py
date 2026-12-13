# -*- coding: utf-8 -*-
"""
sleep_from_tracking.py — sleep analysis from the position files written by track_flies.py.

Used in: Isobe et al., "Male-male interaction-induced sleep in Drosophila melanogaster".

Definition: a fly is immobile in a frame when its displacement from the previous frame is
<= NOISE_THRESHOLD pixels; sleep is immobility lasting SLEEP_THRESHOLD_MIN (5 min) or longer.
The script reports total sleep and sleep in consecutive time bins (default 30 min) for each
tracked fly.

Note on paired tubes: when two flies in one tube contact or overlap, their identities can be
exchanged during tracking, so the values of individual flies in a paired tube are not strictly
individual. In the paper, the values of the two flies in each tube were averaged and the tube
was used as the experimental unit.

Usage
-----
    python sleep_from_tracking.py --folder path/to/csv_files [--fps 2] [--noise 5] [--bin 30]

Input : *_result.csv or *_corrected.csv from track_flies.py
Output: Sleep_Analysis_Summary_<bin>min.csv (one row per fly) and one
        *_sleep_timeline.png per input file, written to the same folder.

The code was written with the assistance of a generative AI tool (Gemini, Google) and was
checked by the authors.
"""

import argparse
import glob
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

SLEEP_THRESHOLD_MIN = 5.0   # sleep = immobility lasting >= 5 min


def analyze_sleep_for_csv(csv_file, fps, noise_threshold, interval_min):
    print(f"\nReading: {os.path.basename(csv_file)}")
    df = pd.read_csv(csv_file, encoding='utf-8-sig')

    sleep_frames_required = int(SLEEP_THRESHOLD_MIN * 60 * fps)   # frames in 5 min
    frames_per_interval = int(interval_min * 60 * fps)             # frames per time bin

    df['Time_Bin'] = (df['Frame'] - 1) // frames_per_interval
    max_bin = df['Time_Bin'].max()
    bin_labels = [f"{int(i * interval_min)}-{int((i + 1) * interval_min)}min" for i in range(max_bin + 1)]

    fly_cols = [c for c in df.columns if c.startswith('ROI_')]
    results = []
    df_sleep_mask = pd.DataFrame({'Frame': df['Frame']})

    for col in fly_cols:
        movement = df[col].diff().abs().fillna(0)                 # displacement from the previous frame
        is_immobile = movement <= noise_threshold                  # movements <= threshold = noise
        bout_ids = (is_immobile != is_immobile.shift()).cumsum()   # consecutive runs
        bout_lengths = is_immobile.groupby(bout_ids).transform('size')
        is_sleep = is_immobile & (bout_lengths >= sleep_frames_required)
        df_sleep_mask[col] = is_sleep

        total_sleep_min = is_sleep.sum() / (fps * 60)
        sleep_by_bin = is_sleep.groupby(df['Time_Bin']).sum() / (fps * 60)

        fly_data = {'File': os.path.basename(csv_file), 'Fly_ID': col,
                    'Total_Sleep (min)': round(total_sleep_min, 2)}
        for i in range(max_bin + 1):
            fly_data[bin_labels[i]] = round(sleep_by_bin.get(i, 0.0), 2)
        results.append(fly_data)

    return results, df, df_sleep_mask


def plot_sleep_activity(df, df_sleep_mask, output_filename, fps, noise_threshold):
    fly_cols = [c for c in df.columns if c.startswith('ROI_')]
    if not fly_cols:
        return
    fig, axes = plt.subplots(len(fly_cols), 1, figsize=(12, 3 * len(fly_cols)), squeeze=False)
    time_min = df['Frame'] / (fps * 60)
    for i, col in enumerate(fly_cols):
        ax = axes[i, 0]
        movement = df[col].diff().abs().fillna(0)
        ax.plot(time_min, movement, color='gray', alpha=0.5, label='Movement')
        ax.fill_between(time_min, 0, movement.max(), where=df_sleep_mask[col],
                        color='blue', alpha=0.3, label='Sleep (>=5 min)')
        ax.axhline(y=noise_threshold, color='red', linestyle='--', linewidth=1,
                   label=f'Noise threshold ({noise_threshold} px)')
        ax.set_title(f"Sleep analysis: {col}")
        ax.set_ylabel("Movement (pixels)")
        ax.set_xlabel("Time (min)")
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_filename, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Sleep analysis from fly tracking CSV files.")
    parser.add_argument("--folder", required=True, help="folder containing *_result.csv / *_corrected.csv")
    parser.add_argument("--fps", type=float, default=2, help="video frame rate (default: 2)")
    parser.add_argument("--noise", type=float, default=5,
                        help="displacement per frame (pixels) at or below which the fly is immobile (default: 5)")
    parser.add_argument("--bin", type=float, default=30.0, help="time-bin length in minutes (default: 30)")
    args = parser.parse_args()

    csv_files = (glob.glob(os.path.join(args.folder, '*_corrected.csv'))
                 + glob.glob(os.path.join(args.folder, '*_result.csv')))
    if not csv_files:
        print(f"No tracking CSV files found in: {args.folder}")
        return

    all_results = []
    for csv_file in csv_files:
        results, df, df_sleep_mask = analyze_sleep_for_csv(csv_file, args.fps, args.noise, args.bin)
        all_results.extend(results)
        graph_filename = csv_file.replace('.csv', '_sleep_timeline.png')
        plot_sleep_activity(df, df_sleep_mask, graph_filename, args.fps, args.noise)
        print(f"  Saved: {os.path.basename(graph_filename)}")

    # Shorter videos have no values in the last bins; these are set to 0
    df_summary = pd.DataFrame(all_results).fillna(0)
    summary_file = os.path.join(args.folder, f'Sleep_Analysis_Summary_{int(args.bin)}min.csv')
    df_summary.to_csv(summary_file, index=False, encoding='utf-8-sig')
    print(f"\nDone. Summary: {os.path.basename(summary_file)}")


if __name__ == "__main__":
    main()
