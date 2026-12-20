# Smart Traffic Intelligence

A Streamlit dashboard for exploring vehicle crossings in a recorded traffic clip. OpenCV reads the video, YOLO11s detects vehicles and BoT-SORT tracks them. The crossing log includes both the instantaneous prediction and the class selected by voting over up to ten observations.

[![Recorded Kütahya traffic simulation showing camera locations and congestion changes](traffic-preview.gif)](Traffic-Demo-Map.mp4?raw=true)

**[▶ Watch the full demo (36 seconds, MP4)](Traffic-Demo-Map.mp4?raw=true)** · [Demo guide](DEMO.md)

The preview shows the map from 00:13 to 00:26. The camera locations are illustrative. Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

## Run on Windows

Use Python 3.10.11 and run these commands from the project root in PowerShell.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

The included numeric CSV supports the overview, monitoring replay and reports. The source video, processed footage and model weights stay local. The demo is a screen recording of the dashboard. To restore the video panels, place the matching original in `data/traffic.mp4` and the H.264 result in `outputs/processed_traffic_web.mp4`. Map tiles require internet access.

## Analyze another recording

Use a separate working copy. These commands replace the frame log and generated outputs. Supply an authorized recording at `data/traffic.mp4` and compatible Ultralytics weights at `yolo11s.pt` in the root. Check the applicable licenses before redistribution.

```powershell
.\.venv\Scripts\python.exe test_detection.py --headless
.\.venv\Scripts\python.exe convert_video.py
.\.venv\Scripts\python.exe traffic_analysis.py
```

Close each plot window to continue chart generation. Restart the dashboard after processing. The default counting line is at y = 550 on a 405 × 720 frame. Review its placement for each new scene.

## Read the results

- **Overview** shows cumulative crossings. The number visible in a frame measures occupancy. Flow is cumulative crossings divided by elapsed minutes, so short clips can produce volatile rates.
- **Video Analysis** has two independent players. **Monitoring** replays recorded CSV measurements for CAM-01. All three Kütahya locations are hypothetical. CAM-02 and CAM-03 have no recordings. The map does not show live traffic.
- Speed is apparent image movement in **px/s**. Real road speed requires camera calibration.
- The score adds up to 50 points for density (25 vehicles saturates it) and up to 50 for slow movement (0 to 80 px/s, inverted). Empty frames score zero. Missing speed with vehicles present yields Unknown. Moderate starts at 45 and High at 75. A continuous run of the same Moderate or High level must span at least 0.500 seconds to confirm an alert.
- **Analytics** shows saved plots. **Reports** uses the complete recording regardless of replay position.

## Local reference run

549 frames over 11.449 seconds yielded 15 crossings, all moving away. The voted classes were 13 cars, one truck, one motorcycle and no buses. Final flow was 78.61 veh/min. The final raw score was 73.43 (Moderate). Six Moderate intervals qualified for alerts. The first frame has no speed or score because motion is not yet available.

The frame log agrees with the crossing records and processing summary. This checks internal consistency only. Detection accuracy, missed vehicles and duplicate real-world counts require independently labeled video.

## File guide

The active path uses `test_detection.py`, `vehicle_tracking.py`, `convert_video.py`, `traffic_analysis.py` and `dashboard.py`. The detector script processes video despite its name. Do not run it as a routine verification step. `main.py` is a local video utility. History, job, PDF and camera helper modules are retained separately from the active dashboard workflow. Local run history, private media, weights and the virtual environment are excluded from Git.
The last Moderate run lasted less than half a second, so the dashboard correctly displays **Pending** at the end.
