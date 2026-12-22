LiftHeightAnalyzer RC5.3.7 — automatic physical measurement

Run from this directory: python app.py
Windows portable: extract the entire ZIP and run LiftHeightAnalyzer_RC53.exe.

Automatic workflow:
1. Put recordings in Experiments/<configuration>/ or select a parent folder.
   Click Start analysis. MP4 files containing 'ignore' are skipped. A folder
   containing MP4s directly also works. Discovery is recursive; each folder
   with its own MP4s is an independent group. Nested folder paths are preserved.
   Directories starting with _analysis are excluded, at every depth. No profile, manual front selection,
   calibration JSON or additional file is needed.
2. Calibration identifies the two graduated rulers and the central copper
   wick. For this fixture, 15 major marks (75 to 5 mm) and five terminal
   positions (4 to 0 mm) establish a piecewise-linear physical scale.
   The 0 mm mark corresponds to FLUID LEVEL on the specified fixture.
   This fixture identity is assumed; the label is not read by OCR.
   The measurement strip is moved away from reflective copper edges only
   when a continuous darker copper core supports the shift. Working strips
   are retained; ruler anchors are evaluated at the new strip position.
   RC5.3.5 fits an inclined centreline from repeated local dark-copper bands.
   Strong fits follow the specimen with row-specific x sampling; weak or
   near-vertical fits retain the previous fixed strip. Paired ruler tick
   lines intersect the fitted axis to define physical anchors and zero.
   Diagnostic height guides indicate representative heights, not the exact
   shape of the liquid front. QA and calibration JSON retain axis evidence.
3. Independent ruler patches estimate per-frame translation; uncertain
   geometry is reported as GEOMETRY_HOLD. Optical edge candidates use
   per-frame dry/wet contrast, local illumination and cross-strip agreement.
4. The detector never accepts positions below physical zero. The dynamic
   lower boundary is last accepted height minus 0.75 mm, or the last
   height in recovery. There is no upper search lock relative to that height.
   Abrupt rises above 1.5 mm require three coherent optical observations
   before moving the boundary; a missing measurement stays missing.
5. The retrospective pass rejects isolated excursions and retains a
   longest nondecreasing subsequence of actual observed heights, preferring
   earlier observations on ties. A rejected observation is not necessarily
   physically false; it is excluded by the agreed monotonic analysis rule.
   No interpolation, clamping, smoothing or synthetic values are used.

Outputs under the selected folder in a timestamped _analysis_v2_* directory,
with per-experiment and per-recording folders plus a ZIP archive:
- calibration.json: paired measured ruler anchors, ROI, source SHA-256.
- calibration_overlay.png: detected ruler marks and physical zero.
- results.csv: raw frame-level optical decisions and candidates.
- results_validated.csv: final accepted or missing heights, original values
  and coordinates, status, rejection reasons and motion estimates.
- trajectory.png: up to 80 actual accepted observations, connected visually by
  straight lines; the full CSV retains every frame and every missing value.
- diagnostic.mp4: final per-frame decisions, including green accepted
  front, red excluded raw front, cyan zero and orange lower boundary.
- simple.mp4: accepted front only; ten diagnostic PNG snapshots.
- Per-experiment comparison and average CSV/plots (matching time bases only),
  overall folder averages, summary.json and ZIP archive. The average is
  calculated only at times when every recording in the folder has an accepted
  observation. The common duration is limited by the shortest recording.
  CSV records the number of available observations even when mean/std are
  blank. Failed recordings or mismatched time bases prevent folder averaging.
  Charts use up to 80 actual points per curve (including first and last),
  connected for display only, with comma-separated units and no chart title.
  Lines are broken when consecutive actual observations are separated by
  more than max(0.25 s, three frame intervals). Axes show the full available
  time base, not only the accepted observations. Sampling and lines do not
  change the full-resolution measurement CSV.
- qa.json / qa_report.json: counts, missing intervals and provenance.
- Batch summary and GUI report QA review for coverage below 80% or a long
  missing interval; these are informational heuristics, not scientific
  acceptance criteria, and do not alter measured values.

Limits:
- Supported geometry is the two-ruler copper wick fixture with 1 mm marks.
  Other geometries must not be assumed calibrated.
- Very close to zero the detector leaves HOLD if there is insufficient
  above-zero wet-side evidence; the first dry frame is never forced to 0.
- Software validation and high detection coverage do not establish physical
  measurement accuracy. Review diagnostic frames for experimental QA.
- Legacy relative-pixel review is retained in source for development only.

Reproducible regression (original videos remain private):
  python -m unittest discover -v
  python regression_video.py input.mp4 new_output_directory
  python regression_video.py input.mp4 existing_output_directory --verify-only
The regression checks source identity, frame and diagnostic counts, raw
candidate provenance, lower-bound compliance, and no fabricated output.

Windows portable CI:
The CI workflow installs Windows x64 FFmpeg/FFprobe, builds the PyInstaller
directory and runs the packaged --self-test. Distribute the complete
dist/LiftHeightAnalyzer_RC53 directory, not the EXE alone. The smoke test
checks imports and both legacy and physical logic; the GUI smoke tests the original window and progress controls; it does not substitute
for a full experimental recording run on the Windows executable.

RC5.3.6 failure diagnostics: failed recordings retain error.json, native and normalized reference frames when readable, a debug overlay, and additional sampled frames. Per-ruler rejection counts and candidate peaks identify calibration failure stages. A separate _analysis_v2_*_failures.zip includes only failure diagnostics and summary. Calibration acceptance is unchanged; no failed recording is included in folder averages.

RC5.3.7 recovers faint measured terminal marks only after strict calibration fails. At least three of the four minor marks must retain the original contrast threshold, terminal candidates must be within 2 px of the observed minor sequence if below the strict prominence threshold, and the complete sequence must recur across neighbouring columns on both arms of each ruler. A coherent paired-ruler image offset up to 12 px is accepted only with smooth per-height correspondence; no zero is extrapolated. Calibration JSON and QA record the recovery and pair modes. Measurement tracking, exports, aggregation and the user interface remain unchanged.


RC5.3.10: Figures/ contains separate publication plots in 600 dpi PNG, PDF and SVG. Missing intervals over the original gap threshold are connected with dashed visual-only lines. CSV and diagnostic plots are unchanged. analysis.log records numbered timestamped stages, recording progress and QA, and is included in the results ZIP. The GUI retains prior run logs until closed.

RC5.3.11: Publication figures connect all valid observations with a single solid line per curve, without dots, dashed spans or a gap legend. The SD band follows available mean/SD observations for presentation only. Original CSV and QA data and diagnostic figures remain unchanged.
