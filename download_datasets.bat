@echo off
REM Download Kaggle Datasets for Speech Emotion Recognition
REM This script downloads RAVDESS, TESS, and SAVEE datasets

echo ============================================================
echo Kaggle Dataset Downloader
echo ============================================================
echo.

REM Check if Kaggle is installed
python -c "import kaggle" 2>nul
if errorlevel 1 (
    echo [WARNING] Kaggle CLI not found in Python!
    echo.
    echo Installing Kaggle CLI...
    python -m pip install kaggle --user
    if errorlevel 1 (
        echo [ERROR] Failed to install Kaggle CLI
        echo.
        echo Please run manually:
        echo   python -m pip install kaggle --user
        echo.
        echo Then CLOSE this cmd window and open a NEW one
        pause
        exit /b 1
    )
    echo.
    echo [OK] Kaggle installed!
    echo.
    echo [IMPORTANT] Please CLOSE this cmd window and open a NEW one
    echo Then run: download_datasets.bat again
    echo.
    pause
    exit /b 0
)

echo [OK] Kaggle CLI is installed
echo.

REM Check if kaggle.json exists
if not exist "%USERPROFILE%\.kaggle\kaggle.json" (
    echo [ERROR] kaggle.json not found!
    echo.
    echo Please follow these steps:
    echo 1. Go to https://www.kaggle.com/settings
    echo 2. Scroll to "API" section
    echo 3. Click "Create New API Token"
    echo 4. Save kaggle.json to: %USERPROFILE%\.kaggle\
    echo.
    pause
    exit /b 1
)

echo [OK] Found kaggle.json
echo.

REM Create datasets directory
set DATASET_DIR=datasets
if not exist %DATASET_DIR% mkdir %DATASET_DIR%

echo ============================================================
echo Downloading Dataset 1/3: RAVDESS (Emotional Speech Audio)
echo ============================================================
echo Size: ~400 MB
echo.

python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api = KaggleApi(); api.authenticate(); api.dataset_download_files('uwrfkaggle/ravdess-emotional-speech-audio', path='%DATASET_DIR%', unzip=False)"
if errorlevel 1 (
    echo [ERROR] Failed to download RAVDESS dataset
    pause
    exit /b 1
)

echo [OK] RAVDESS downloaded
echo.

echo ============================================================
echo Downloading Dataset 2/3: TESS (Toronto Emotional Speech Set)
echo ============================================================
echo Size: ~500 MB
echo.

python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api = KaggleApi(); api.authenticate(); api.dataset_download_files('ejlok1/toronto-emotional-speech-set-tess', path='%DATASET_DIR%', unzip=False)"
if errorlevel 1 (
    echo [ERROR] Failed to download TESS dataset
    pause
    exit /b 1
)

echo [OK] TESS downloaded
echo.

echo ============================================================
echo Downloading Dataset 3/3: SAVEE (Surrey Audio-Visual Expressed Emotion)
echo ============================================================
echo Size: ~100 MB
echo.

python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api = KaggleApi(); api.authenticate(); api.dataset_download_files('ejlok1/surrey-audiovisual-expressed-emotion-savee', path='%DATASET_DIR%', unzip=False)"
if errorlevel 1 (
    echo [ERROR] Failed to download SAVEE dataset
    pause
    exit /b 1
)

echo [OK] SAVEE downloaded
echo.

echo ============================================================
echo Extracting datasets...
echo ============================================================

REM Extract RAVDESS
echo Extracting RAVDESS...
tar -xf %DATASET_DIR%\ravdess-emotional-speech-audio.zip -C %DATASET_DIR%
if errorlevel 1 (
    echo [WARNING] tar failed, trying PowerShell...
    powershell -command "Expand-Archive -Path '%DATASET_DIR%\ravdess-emotional-speech-audio.zip' -DestinationPath '%DATASET_DIR%' -Force"
)

REM Extract TESS
echo Extracting TESS...
tar -xf %DATASET_DIR%\toronto-emotional-speech-set-tess.zip -C %DATASET_DIR%
if errorlevel 1 (
    echo [WARNING] tar failed, trying PowerShell...
    powershell -command "Expand-Archive -Path '%DATASET_DIR%\toronto-emotional-speech-set-tess.zip' -DestinationPath '%DATASET_DIR%' -Force"
)

REM Extract SAVEE
echo Extracting SAVEE...
tar -xf %DATASET_DIR%\surrey-audiovisual-expressed-emotion-savee.zip -C %DATASET_DIR%
if errorlevel 1 (
    echo [WARNING] tar failed, trying PowerShell...
    powershell -command "Expand-Archive -Path '%DATASET_DIR%\surrey-audiovisual-expressed-emotion-savee.zip' -DestinationPath '%DATASET_DIR%' -Force"
)

echo.
echo ============================================================
echo Download Complete!
echo ============================================================
echo.
echo Datasets saved to: %CD%\%DATASET_DIR%
echo.
echo Next steps:
echo 1. Run the Jupyter notebook to prepare the dataset
echo 2. Or run: python prepare_local_dataset.py
echo 3. Then train: python train_binary_excitement.py
echo.
pause
