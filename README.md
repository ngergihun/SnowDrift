# SnowDrift

AutoScan contains PySide6 GUI tools and measurement scripts for neaSNOM AFM, rapid-scan, and step-scan workflows.

## Requirements

- Windows with access to the neaSNOM/neaSCAN instrument network.
- Python 3.9 is recommended. This project has been tested with:
  `C:\Users\neaspec\AppData\Local\Programs\Python\Python39\python.exe`
- The neaSNOM SDK Python packages must already be installed for the same Python environment:
  `nea_tools`, `neaspec`, and `Nea.*`.

The public Python dependencies are listed in `requirements.txt`.

## Installation

From this project folder:

```powershell
cd "C:\Users\neaspec\Documents\New project"
```

Create and activate a virtual environment with Python 3.9:

```powershell
& "C:\Users\neaspec\AppData\Local\Programs\Python\Python39\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install public dependencies:

```powershell
python -m pip install -r requirements.txt
```

Install the project in editable mode:

```powershell
python -m pip install -e .
```

If the editable install cannot import `nea_tools`, install or configure the neaSNOM SDK for this same Python environment before running hardware workflows.

## Running The GUI

After installation:

```powershell
autoscan-gui
```

Or run the script directly:

```powershell
python step_scan_app.py
```

The GUI can open without the neaSNOM SDK, but connecting to the instrument and measuring require the SDK and network access.
The GUI starts with a dark theme and blue accent. Use **Menu > Light theme**
to switch appearance and **Menu > Style** to choose an accent color.
The GUI uses `scan_control.neaSNOM` to connect; SDK modules requiring the microscope context are imported after the connection is established. Disconnect leaves the tip where it is: if it is in contact with the sample, it stays in contact until it is retracted in neaSCAN.
The SDK modules are loaded again for each connection, so the GUI can reconnect without a restart.
Single measurements use the SDK's `Whitelight` scan when available, otherwise `scan_control.CustomWhiteLightScan`. The custom fallback passes the wavelength parameter to the SDK scan-parameter setter.
Without an instrument connection, the Overview Map Start button loads `test_image.gwy` through `pySNOM.readers.GwyReader` to simulate a measurement: the raw channels are shown as a channel dictionary (for example `Z`, `M1A`), and a `WhiteLightScanParameters` built from the file (position, size and pixels; other settings from the Overview Map fields) is stored with the image. The displayed image is always scaled using these stored parameters; the Overview Map fields are only read when a new overview measurement is started and never move or rescale an existing image. When a measurement is displayed, its area becomes the new default view (right-click resets to it); before any measurement the default is 5 × 5 µm centred on (50, 50) µm.

The Overview Map Start button, when connected, runs `CustomWhiteLightScan` using a snapshot of the Overview Map fields, including its mirror position and rotation in degrees. It uses the existing approach routine and displays the returned channels in the image preview.
Draw a reference rectangle before using the Drift reference Start button. It runs `CustomWhiteLightScan` with a snapshot of the reference fields, including its separate mirror position. The returned channels replace the preview, which is drawn at its physical position.

The image view is independent of the UI parameters: it starts as a 5 × 5 µm area centred on (50, 50) µm. Scroll the wheel to zoom about the cursor (each axis is limited to 0–100 µm, so the view can zoom out to at most 100 × 100 µm and cannot be panned beyond that), left-drag the empty display to pan (while an overlay tool is active in Rapid Scan or the reference tool is armed, left-drag draws, so pan with the middle button instead), and right-click to reset the view.
The custom scan waits for the SDK scan-end event; measurement controls remain disabled if that event is not received.
Numeric GUI controls use a dot as the decimal separator regardless of the system locale.
After a single measurement, use the Channel selector below the image to display any returned channel without measuring again.
Before the first measurement, the selector offers Z, M1A, M1P, and O2A. Measurements retain the selected channel when available; otherwise, the first returned channel is displayed.
The image crosshair marks the tip position in physical coordinates, initially (50, 50) µm; it is hidden when outside the displayed scan area. While connected it follows the real tip. Drag the crosshair to move the tip: on release, the instrument is told to move there at 1 µm/s (`scan_control.move_tip`). Press another mouse button while dragging, or release outside the image, to cancel. It cannot be dragged while measuring; without a connection only the marker moves. Set its size with `image_preview.set_tip_marker_scale(scale)`; the GUI starts at scale 0.5. Scan parameter positions also default to (50, 50) µm.
The button in the Overview Map Scan area row outlines that area in the image, with a cross at its center. The outline follows the position and area fields and cannot be edited with the mouse. Like the images, it is drawn without the rotation.
Overlay tools appear to the right of the image and are enabled in the Rapid Scan tab.
The Overview Map Drift reference controls are enabled independently of the Rapid Scan drift-correction checkbox. The Rapid Scan workflow is not yet implemented.
The Overview Map Reference area tool draws one rectangle without grid points and deactivates after a valid drawing. Position and area are unset and cannot be edited until a rectangle is drawn. The rectangle can then be moved, resized, edited through the fields, or deleted; select the tool again to replace it. Its position and size stay synchronized with the reference fields, rounded to four decimal places. Deleting it clears the reference parameters and requires a new rectangle before scanning; other reference settings remain unchanged. Selections outside the control ranges or too small to represent are rejected with a status message. The tool also emits `ImagePreview.scan_region_selected` with a `StepScanParameters` copy containing the unrounded physical center and size. The other overlay tools remain available only in Rapid Scan; each deactivates after one overlay is drawn and must be selected again. Double-click a tool button to keep it active for repeated drawing; click it again to deactivate it.
`StepScanParameters` extends `BasicScanParameters`; use keyword arguments when constructing these dataclasses.
The GUI exposes live `overview_map_parameters` and `step_scan_parameters` instances. `reference_area_parameters` is `None` until a reference rectangle is drawn and after it is deleted. Step-scan basic fields remain independent of Overview Map edits. The existing single-measurement workflow still uses Overview Map geometry and the Step Scan IFG start position.

## Configuration

`config.yaml` stores the neaSNOM fingerprint and SDK DLL path:

```yaml
fingerprint: 'af3b0d0f-cdbb-4555-9bdb-6fe200b64b51'
path_to_dll: r"\\nea-server\updates\Application Files\neaSCAN_2_1_11915_0"
```

`settings.yaml` stores scan defaults used by the older scanner app workflow.

## Logs

The GUI writes a log to `~/.snowdrift/logs/snowdrift.log`, or to the folder
named by the `SNOWDRIFT_LOG_DIR` environment variable. Menu → Show log folder
opens it. The file keeps the last 50 MB, in files of 5 MB.

The log records connecting and disconnecting, every measurement with its
parameters, every image or spectrum of a sequence with the measured drift and
correction, how each measurement ended, and every error with its traceback,
including errors that the GUI only reports in a message box or the status
bar. The console shows the same records from INFO up; the file also keeps
DEBUG records, such as the scan progress every 10 %.

## Common Commands

Compile-check the GUI:

```powershell
python -m py_compile step_scan_app.py
```

Install notebook/development helpers:

```powershell
python -m pip install -r requirements-dev.txt
```

Run the drift-corrected step-scan script:

```powershell
python DriftCorrectedStepscan.py
```

## Notes

- `nea_tools`, `neaspec`, and `Nea.Client.*` are SDK/runtime modules, not normal project source files.
- The step-scan script currently executes measurement code at import/run time. Use it only when the instrument is ready.
- The GUI is the preferred entry point for interactive operation.
