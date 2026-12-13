# fly-video-tracking-sleep

Video-tracking and sleep-analysis scripts used in:

> Isobe I, Ueno T, Sakamoto E, Kume S, Kume K, Tomita J. Male-male interaction-induced sleep in
> *Drosophila melanogaster*. (under review)

The scripts measure the position of each fly in DAM-type glass tubes from infrared video and
calculate sleep, defined as immobility lasting 5 min or longer.

## Requirements

- Python 3.8 or later
- Packages in `requirements.txt` (OpenCV, NumPy, pandas, SciPy, Matplotlib)

```
pip install -r requirements.txt
```

ROI selection opens a window, so `track_flies.py` must be run on a computer with a display.

## Usage

### 1. Tracking (`track_flies.py`)

```
python track_flies.py --folder path/to/videos --ext "*.avi"
```

A window shows the first frame of the first video. For each tube:

1. click two corners to draw a region of interest (ROI);
2. click inside the ROI once per fly in the tube;
3. press **Space** to confirm and draw the next ROI.

Press **q** to finish and start the analysis. The same ROIs are used for every video in the folder.

For each video, the script writes `<video>_result.csv` (frame number and the position of each fly
along the tube, in pixels within the ROI) and `<video>_result_graph.png` (position traces).

Detection: frames are brightness-normalized, blurred and binarized with an adaptive threshold;
dark blobs of 50–500 pixels are taken as flies, and the fly position is the centre of the smallest
upright rectangle enclosing each blob. Detections are assigned to tracks with a constant-velocity
prediction and the Hungarian algorithm. Missing positions (e.g. when two flies overlap) are filled
by linear interpolation.

### 2. Sleep analysis (`sleep_from_tracking.py`)

```
python sleep_from_tracking.py --folder path/to/csv_files --fps 2 --noise 5 --bin 30
```

| Option | Meaning | Value used in the paper |
| --- | --- | --- |
| `--fps` | video frame rate | 2 |
| `--noise` | displacement between frames (pixels) at or below which the fly is scored as immobile | 5 |
| `--bin` | length of the time bins for the time course (min) | 30 |

Sleep is immobility lasting 5 min or longer. The script writes
`Sleep_Analysis_Summary_30min.csv` (total sleep and sleep per bin for each fly) and a
`*_sleep_timeline.png` for each input file.

## Notes

- **Paired tubes.** When two flies in one tube contact or overlap, the tracker can exchange their
  identities, so the values of the individual flies in a paired tube are not strictly individual.
  In the paper, the two flies in each tube were averaged and the tube was used as the experimental
  unit. Optional manual ID corrections can be entered in `ID_CORRECTIONS` in `track_flies.py`.
- **Position-based scoring.** Movements that do not displace the body centre (e.g. grooming or
  feeding at a fixed position) are scored as immobility.
- **Threshold.** As in Donelson et al. (2012, *PLoS ONE* 7: e37250), the movement threshold was
  chosen by comparing several values; 5, 10 and 15 pixels (body length, ~30 pixels) gave nearly
  identical sleep estimates.

## Development note

The code was written with the assistance of a generative AI tool (Gemini, Google) and was checked
by the authors.

## License

MIT License (see `LICENSE`).
