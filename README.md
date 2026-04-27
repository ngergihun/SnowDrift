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
python step_scan_gui.py
```

The GUI can open without the neaSNOM SDK, but connecting to the instrument and measuring require the SDK and network access.

## Configuration

`config.yaml` stores the neaSNOM fingerprint and SDK DLL path:

```yaml
fingerprint: 'af3b0d0f-cdbb-4555-9bdb-6fe200b64b51'
path_to_dll: r"\\nea-server\updates\Application Files\neaSCAN_2_1_11915_0"
```

`settings.yaml` stores scan defaults used by the older scanner app workflow.

## Common Commands

Compile-check the GUI:

```powershell
python -m py_compile step_scan_gui.py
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
