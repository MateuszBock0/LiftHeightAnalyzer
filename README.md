# Lift Height Analyzer

## RC5.3.7 Windows portable (pre-release)

Download the Windows portable ZIP from [Releases](https://github.com/MateuszBock0/LiftHeightAnalyzer/releases). Extract the entire archive and run `LiftHeightAnalyzer_RC53.exe` with its `_internal` folder beside it. The restored desktop interface uses **Select folder...**, **Start analysis**, live progress, analysis log and **Open results folder**. Select the parent containing experiment folders or use the included Experiments folder. No Python installation is required.

RC5.3 automatically calibrates the specified two-ruler copper wick fixture, estimates ruler-relative translation, tracks the physical front and exports original observations, a nondecreasing retained subsequence, plots, diagnostic video and QA. Missing measurements are not filled. RC5.3.3 calculates folder averages only at common valid observation times across all recordings and displays up to 80 actual markers per curve. Full CSV files retain every frame. RC5.3.3 discovers nested experiment folders recursively, skips previous analysis output directories, preserves the relative output structure and warns about low coverage or long missing intervals. Plots break at long gaps and show the full available time base. See [RC5.3 user and regression documentation](rc53_portable/README.txt).

RC5.3.1 passed the packaged Windows smoke tests; four original recordings (10,788 frames) passed source-level analysis and both video export checks. RC5.3.2 retains the same physical detector and has been replay-tested on those verified measurement outputs. Full Windows GUI video regression and independent scientific accuracy validation remain outstanding.

RC5.3.4 adds reference-only glare-aware selection of the porous-copper measurement strip. The original strip is retained when it is already largely within the continuous darker copper core. The corrected strip is calibrated at its actual horizontal position. A private exported-video candidate replay recovered candidates in 1685 of 1686 previously missing frames, but is not a full original-video regression. Scientific validation remains provisional.

RC5.3.5 fits a reference-only inclined porous-copper centreline from repeated local cross sections. Height anchors intersect the axis with paired ruler tick lines; optical sampling follows the axis and recorded translation. A weak fit or negligible drift retains the fixed ROI. Diagnostic height guides are representative iso-height lines, not a reconstruction of the physical front shape. Four original-video profile/tracker replays (10,788 frames, recorded translations and FFmpeg resizing) retained 10,151 measurements versus 10,129 with the fixed ROI; final heights differed by at most 0.19 mm. The defective video's exported missing-frame candidate replay is not a full original-video validation.


RC5.3.6 adds automatic failure evidence (reference frames, ruler candidate overlay, stage, per-ruler rejection counts, and a compact separate failures ZIP). Calibration thresholds and scientific measurement acceptance are unchanged.


RC5.3.7 recovers faint measured terminal marks only after strict calibration fails. At least three of the four minor marks must retain the original contrast threshold, terminal candidates must be within 2 px of the observed minor sequence if below the strict prominence threshold, and the complete sequence must recur across neighbouring columns on both arms of each ruler. A coherent paired-ruler image offset up to 12 px is accepted only with smooth per-height correspondence; no zero is extrapolated. Calibration JSON and QA record the recovery and pair modes. Measurement tracking, exports, aggregation and the user interface remain unchanged.

## Legacy application instructions (RC5.2 and earlier)

The following instructions concern earlier versions, not the RC5.3 physical measurement engine.

Lift Height Analyzer is a portable Windows application for automatic analysis of capillary-rise experiment videos.

You do **not** need to install Python, pip, OpenCV, NumPy, Matplotlib, VS Code, or any other development software.

Internet access is not required to run the already-built application.

## Quick start

1. Extract the downloaded ZIP file.

2. Open the extracted `LiftHeightAnalyzer` folder.

3. Put your experiment folders inside the included `Experiments` folder.

Example:

```text
LiftHeightAnalyzer/
├── LiftHeightAnalyzer.exe
├── _internal/
├── README_USER.txt
├── README_USER.md
└── Experiments/
    ├── 0deg/
    │   ├── test_01.mp4
    │   └── test_02.mp4
    ├── 30deg/
    │   ├── test_01.mp4
    │   └── test_02.mp4
    └── 60deg/
        ├── test_01.mp4
        └── test_02.mp4
```

Each experiment folder may contain one or more `.mp4` files.

4. Double-click `LiftHeightAnalyzer.exe`.

5. The application automatically uses the included `Experiments` folder.

6. Click **Start analysis**.

7. Wait until the analysis is finished.

8. Results are created automatically in:

```text
Experiments\_analysis
```

## Results

For every analysed video, the program creates:

- a marked MP4 video showing the detected/tracked liquid front;
- a CSV file containing the numerical results;
- a geometry-check PNG;
- a plot showing raw, smoothed and tracked capillary-rise data.

For every experiment folder, the program creates:

- a comparison plot of all tracked runs;
- an average tracked capillary-rise plot;
- an average tracked capillary-rise CSV.

For all experiment folders together, the program creates:

- `all_folder_averages.png`

## Important

Keep the complete `LiftHeightAnalyzer` folder together.

Do **not** move `LiftHeightAnalyzer.exe` away from the `_internal` folder. The `_internal` folder contains components required by the application.

## Optional: use a different data folder

Normally, simply put your experiment folders inside the included `Experiments` folder and click **Start analysis**.

If your measurements are already stored somewhere else, click **Select folder...** and select the folder that directly contains the experiment subfolders.

Example:

```text
D:\Measurements\
├── 0deg\
├── 30deg\
└── 60deg\
```

The program then creates:

```text
D:\Measurements\_analysis
```

This is optional. For normal use, use the included `Experiments` folder.

## Tracking method

The primary result is the tracked capillary-rise curve.

A new higher liquid-front position is accepted only when:

- it is above the previously confirmed position;
- the detections meet the configured detection-quality threshold;
- at least 3 of 5 consecutive frames support approximately the same height.

After a level is confirmed, the tracked physical front is not allowed to decrease.

Experiment-folder averages are calculated from the tracked curves.

## Windows security message

Because this is a portable research application and may not be digitally signed, Windows may display a SmartScreen warning the first time it is opened on a new computer.

Only run the application if you received the ZIP from a trusted source.
