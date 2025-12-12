@echo off
REM Setup Kaggle API Token
REM This script creates the .kaggle folder and guides you through token setup

echo ============================================================
echo Kaggle API Token Setup
echo ============================================================
echo.

REM Create .kaggle directory
set KAGGLE_DIR=%USERPROFILE%\.kaggle

if not exist "%KAGGLE_DIR%" (
    echo Creating .kaggle directory...
    mkdir "%KAGGLE_DIR%"
    echo [OK] Created: %KAGGLE_DIR%
) else (
    echo [OK] Directory already exists: %KAGGLE_DIR%
)

echo.

REM Check if kaggle.json already exists
if exist "%KAGGLE_DIR%\kaggle.json" (
    echo [OK] kaggle.json already exists!
    echo Location: %KAGGLE_DIR%\kaggle.json
    echo.
    echo If you want to replace it:
    echo 1. Delete the existing file
    echo 2. Download new token from Kaggle
    echo 3. Run this script again
    echo.
    pause
    exit /b 0
)

REM Create template kaggle.json
echo Creating kaggle.json template...
echo.

(
echo {
echo   "username": "ZeyadElHessy",
echo   "key": "KGAT_0f023f8ffd579600b70f4bca1dc63933"
echo }
) > "%KAGGLE_DIR%\kaggle.json"

echo [OK] Created template file: %KAGGLE_DIR%\kaggle.json
echo.
echo ============================================================
echo NEXT STEPS:
echo ============================================================
echo.
echo 1. Go to: https://www.kaggle.com/settings
echo    ^(You need to login first^)
echo.
echo 2. Scroll down to the "API" section
echo.
echo 3. Click "Create New API Token"
echo    ^(This will download kaggle.json to your Downloads folder^)
echo.
echo 4. The downloaded kaggle.json will replace the template file.
echo    Copy it to: %KAGGLE_DIR%
echo.
echo    Quick way - Run this command in cmd:
echo    copy %%USERPROFILE%%\Downloads\kaggle.json %KAGGLE_DIR%\
echo.
echo 5. After copying the real kaggle.json, run:
echo    download_datasets.bat
echo.
echo ============================================================
echo.

REM Open the folder in Explorer
echo Opening .kaggle folder in Explorer...
explorer "%KAGGLE_DIR%"

echo.
echo Press any key to open Kaggle settings page in browser...
pause >nul

REM Open Kaggle settings page
start https://www.kaggle.com/settings

echo.
echo After downloading kaggle.json from Kaggle:
echo 1. Copy it to the folder that just opened
echo 2. Run: download_datasets.bat
echo.
pause
