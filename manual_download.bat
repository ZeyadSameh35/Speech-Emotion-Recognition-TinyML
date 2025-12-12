@echo off
REM Manual Dataset Download Instructions
echo ============================================================
echo Manual Kaggle Dataset Download
echo ============================================================
echo.
echo The automated download requires accepting terms on Kaggle.
echo Please follow these steps:
echo.
echo ============================================================
echo Step 1: Accept Dataset Terms
echo ============================================================
echo.
echo Open these links in your browser and click "Download":
echo.
echo 1. RAVDESS Dataset (OPTIONAL - may not be available):
echo    Search "RAVDESS" on https://www.kaggle.com/datasets
echo    Or skip - TESS and SAVEE are sufficient!
echo.
echo 2. TESS Dataset (REQUIRED):
echo    https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess
echo.
echo 3. SAVEE Dataset (REQUIRED):
echo    https://www.kaggle.com/datasets/ejlok1/surrey-audiovisual-expressed-emotion-savee
echo.
echo This will download ZIP files to your Downloads folder.
echo.
pause
echo.
echo ============================================================
echo Step 2: Move Files
echo ============================================================
echo.
echo Creating datasets folder...
if not exist datasets mkdir datasets
echo.
echo Now move the downloaded ZIP files from Downloads to datasets folder:
echo.
echo FROM: %USERPROFILE%\Downloads\
echo   TO: %CD%\datasets\
echo.
echo Files to move:
echo   - ravdess-emotional-speech-audio.zip
echo   - toronto-emotional-speech-set-tess.zip
echo   - surrey-audiovisual-expressed-emotion-savee.zip
echo.
echo Opening folders for you...
start "" "%USERPROFILE%\Downloads"
start "" "%CD%\datasets"
echo.
pause
echo.
echo ============================================================
echo Step 3: Extract Files
echo ============================================================
echo.
echo Extracting datasets...
echo.

if exist "datasets\ravdess-emotional-speech-audio.zip" (
    echo Extracting RAVDESS...
    tar -xf datasets\ravdess-emotional-speech-audio.zip -C datasets
    if errorlevel 1 (
        powershell -command "Expand-Archive -Path 'datasets\ravdess-emotional-speech-audio.zip' -DestinationPath 'datasets' -Force"
    )
    echo [OK] RAVDESS extracted
) else (
    echo [SKIP] ravdess-emotional-speech-audio.zip not found
)

if exist "datasets\toronto-emotional-speech-set-tess.zip" (
    echo Extracting TESS...
    tar -xf datasets\toronto-emotional-speech-set-tess.zip -C datasets
    if errorlevel 1 (
        powershell -command "Expand-Archive -Path 'datasets\toronto-emotional-speech-set-tess.zip' -DestinationPath 'datasets' -Force"
    )
    echo [OK] TESS extracted
) else (
    echo [SKIP] toronto-emotional-speech-set-tess.zip not found
)

if exist "datasets\surrey-audiovisual-expressed-emotion-savee.zip" (
    echo Extracting SAVEE...
    tar -xf datasets\surrey-audiovisual-expressed-emotion-savee.zip -C datasets
    if errorlevel 1 (
        powershell -command "Expand-Archive -Path 'datasets\surrey-audiovisual-expressed-emotion-savee.zip' -DestinationPath 'datasets' -Force"
    )
    echo [OK] SAVEE extracted
) else (
    echo [SKIP] surrey-audiovisual-expressed-emotion-savee.zip not found
)

echo.
echo ============================================================
echo Done!
echo ============================================================
echo.
echo Check datasets folder to verify files are extracted.
echo.
echo Next steps:
echo 1. Update paths in Jupyter notebook
echo 2. Run: python train_binary_excitement.py
echo.
pause
