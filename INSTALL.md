# Installation Guide

## 1. Choose Python

Use Python 3.9 for best compatibility with the neaSNOM SDK:

```powershell
& "C:\Users\neaspec\AppData\Local\Programs\Python\Python39\python.exe" --version
```

## 2. Create A Virtual Environment

```powershell
cd "C:\Users\neaspec\Documents\New project"
& "C:\Users\neaspec\AppData\Local\Programs\Python\Python39\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

## 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

## 4. Install The Project

```powershell
python -m pip install -e .
```

This adds the `autoscan-gui` command.

## 5. Verify The neaSNOM SDK

Run:

```powershell
python -c "import nea_tools; print('nea_tools ok')"
```

If this fails, install/configure the neaSNOM SDK for this Python environment. The public requirements file does not install `nea_tools`.

## 6. Start The GUI

```powershell
autoscan-gui
```

Or:

```powershell
python step_scan_gui.py
```

## Troubleshooting

If `PySide6` import fails:

```powershell
python -m pip install PySide6
```

If connecting to `nea-server` fails, check:

- The PC is on the instrument network.
- `config.yaml` has the correct fingerprint and DLL path.
- The neaSNOM SDK is installed for the same Python interpreter.
- Another application is not already using the instrument connection.
