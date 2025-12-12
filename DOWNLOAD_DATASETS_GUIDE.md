# Downloading Kaggle Datasets - Step by Step Guide

This guide walks you through downloading the required datasets using **cmd** (Command Prompt).

---

## 📋 Prerequisites

- Python installed
- Internet connection
- Kaggle account (free)
- ~1 GB free disk space

---

## 🔐 Step 1: Set Up Kaggle API

### 1.1 Create Kaggle Account

Go to [https://www.kaggle.com/](https://www.kaggle.com/) and create a free account if you don't have one.

### 1.2 Get Your API Token

1. Log in to Kaggle
2. Click your profile picture (top right)
3. Select **"Settings"**
4. Scroll down to **"API"** section
5. Click **"Create New API Token"**
6. This downloads a file called `kaggle.json`

### 1.3 Install Kaggle CLI

Open **Command Prompt (cmd)** and run:

```cmd
pip install kaggle
```

Wait for installation to complete.

### 1.4 Place API Token

Move the `kaggle.json` file to:

```
C:\Users\LOQ\.kaggle\kaggle.json
```

**If the `.kaggle` folder doesn't exist, create it:**

```cmd
mkdir C:\Users\LOQ\.kaggle
```

Then move your `kaggle.json` there.

---

## 📥 Step 2: Download Datasets (Automated)

### Option A: Use Batch Script (Easiest)

1. Open **Command Prompt (cmd)**
2. Navigate to your project folder:
   ```cmd
   cd C:\Users\LOQ\Documents\GitHub\Speech-Emotion-Recognition-TinyML
   ```

3. Run the download script:
   ```cmd
   download_datasets.bat
   ```

This will automatically download and extract all 3 datasets (~1 GB total).

---

### Option B: Manual Download (Step by Step)

If the batch script doesn't work, follow these manual steps:

#### 1. Open Command Prompt (cmd)

```cmd
cd C:\Users\LOQ\Documents\GitHub\Speech-Emotion-Recognition-TinyML
```

#### 2. Create datasets folder

```cmd
mkdir datasets
```

#### 3. Download RAVDESS Dataset

```cmd
kaggle datasets download -d uwrfkaggle/ravdess-emotional-speech-audio -p datasets
```

**Size:** ~400 MB  
**Wait** for download to complete (progress will show).

#### 4. Download TESS Dataset

```cmd
kaggle datasets download -d ejlok1/toronto-emotional-speech-set-tess -p datasets
```

**Size:** ~500 MB  
**Wait** for download to complete.

#### 5. Download SAVEE Dataset

```cmd
kaggle datasets download -d ejlok1/surrey-audiovisual-expressed-emotion-savee -p datasets
```

**Size:** ~100 MB  
**Wait** for download to complete.

#### 6. Extract ZIP files

**Using tar (built into Windows 10+):**

```cmd
tar -xf datasets\ravdess-emotional-speech-audio.zip -C datasets
tar -xf datasets\toronto-emotional-speech-set-tess.zip -C datasets
tar -xf datasets\surrey-audiovisual-expressed-emotion-savee.zip -C datasets
```

**Or extract manually:** Right-click each ZIP file → Extract All

---

## 📁 Step 3: Verify Dataset Structure

Your folder structure should look like:

```
Speech-Emotion-Recognition-TinyML/
├── datasets/
│   ├── ravdess-emotional-speech-audio.zip
│   ├── toronto-emotional-speech-set-tess.zip
│   ├── surrey-audiovisual-expressed-emotion-savee.zip
│   ├── audio_speech_actors_01-24/
│   │   ├── Actor_01/
│   │   │   ├── 03-01-01-01-01-01-01.wav
│   │   │   └── ...
│   │   └── ...
│   ├── tess toronto emotional speech set data/
│   │   └── TESS Toronto emotional speech set data/
│   │       ├── OAF_angry/
│   │       ├── YAF_happy/
│   │       └── ...
│   └── ALL/
│       ├── DC_a01.wav
│       └── ...
└── ...
```

---

## 🔧 Step 4: Update Dataset Paths

Open the Jupyter notebook `01_TFLite_Model_Preparation.ipynb` and update the paths:

```python
# Change from:
Ravdess = "/kaggle/input/ravdess-emotional-speech-audio/audio_speech_actors_01-24/"
Tess = "/kaggle/input/toronto-emotional-speech-set-tess/tess toronto emotional speech set data/TESS Toronto emotional speech set data/"
Savee = "/kaggle/input/surrey-audiovisual-expressed-emotion-savee/ALL/"

# To:
Ravdess = "datasets/audio_speech_actors_01-24/"
Tess = "datasets/tess toronto emotional speech set data/TESS Toronto emotional speech set data/"
Savee = "datasets/ALL/"
```

---

## ▶️ Step 5: Generate data_path.csv

### Option A: Run Jupyter Notebook

```cmd
jupyter notebook 01_TFLite_Model_Preparation.ipynb
```

Run cells up to where `data_path.csv` is created (around cell 10).

### Option B: Use Python Script

Create a simple script to generate the CSV:

```cmd
python prepare_local_dataset.py
```

When prompted, enter: `datasets`

---

## ✅ Step 6: Start Training

Now you can train your model:

```cmd
python train_binary_excitement.py
```

---

## ❓ Troubleshooting

### "kaggle: command not found"

**Solution:**
```cmd
python -m pip install --user kaggle
```

Then close and reopen cmd.

### "401 Unauthorized"

**Solution:**
- Delete old `kaggle.json`
- Download new API token from Kaggle
- Place in `C:\Users\LOQ\.kaggle\`

### "Could not find kaggle.json"

**Solution:**
```cmd
dir C:\Users\LOQ\.kaggle\kaggle.json
```

If not found, create folder and copy file:
```cmd
mkdir C:\Users\LOQ\.kaggle
copy Downloads\kaggle.json C:\Users\LOQ\.kaggle\
```

### Download is slow

**Solution:**
- Use a wired connection if possible
- Downloads are ~1 GB total, may take 10-30 minutes
- Can download one at a time if needed

### Extraction fails

**Solution:**
- Extract manually with 7-Zip or WinRAR
- Or use Windows built-in: Right-click → Extract All

---

## 📊 Expected Download Times

| Dataset | Size | Typical Time (10 Mbps) |
|---------|------|----------------------|
| RAVDESS | 400 MB | ~5-10 minutes |
| TESS | 500 MB | ~7-12 minutes |
| SAVEE | 100 MB | ~2-5 minutes |
| **Total** | **1 GB** | **15-30 minutes** |

---

## 🎯 Next Steps

After successfully downloading:

1. ✅ Datasets downloaded and extracted
2. 🔄 Update notebook paths
3. 🔄 Generate `data_path.csv`
4. 🔄 Run `python train_binary_excitement.py`
5. 🔄 Convert to TFLite: `python convert_to_tflite.py`
6. 🔄 Deploy to Pico W

---

**Need help?** Check the main [README.md](README.md) or [BINARY_EXCITEMENT_QUICKSTART.md](BINARY_EXCITEMENT_QUICKSTART.md)
