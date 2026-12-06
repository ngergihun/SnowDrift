@echo off
powershell -Command "C:\Users\neaspec\AppData\Local\Programs\Python\Python39\python.exe D:\code\AutoScanner\DriftCorrectedStepscan.py | Tee-Object -FilePath log.step-scan.txt"