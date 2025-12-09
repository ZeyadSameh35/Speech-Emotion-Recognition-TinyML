# Installing 64-bit Python for TensorFlow

## ⚠️ Current Issue
You're currently using **32-bit Python 3.9**, which doesn't support TensorFlow.

## ✅ Solution: Install 64-bit Python

### Step 1: Download Python 3.10 (64-bit)

1. Go to: https://www.python.org/downloads/release/python-31019/
2. Scroll down to "Files"
3. Download: **"Windows installer (64-bit)"** 
   - File name: `python-3.10.19-amd64.exe`
   - NOT the source code (`.tar.xz` file)

### Step 2: Install Python

1. Run the downloaded `.exe` file
2. ⚠️ **IMPORTANT**: Check ☑️ **"Add Python to PATH"**
3. Click "Install Now"
4. Wait for installation to complete

### Step 3: Verify Installation

Open a **NEW** Command Prompt or PowerShell and run:

```powershell
python --version
```

Should show: `Python 3.10.19`

Check if it's 64-bit:
```powershell
python -c "import sys; print('64-bit' if sys.maxsize > 2**32 else '32-bit')"
```

Should show: `64-bit`

### Step 4: Install Dependencies

Navigate to the project folder and install packages:

```powershell
cd c:\Users\LOQ\Documents\GitHub\Speech-Emotion-Recognition-TinyML
pip install -r requirements.txt
```

This will install:
- numpy
- pandas
- tensorflow
- librosa
- matplotlib
- scikit-learn
- and other dependencies

### Step 5: Restart VS Code

1. Close VS Code completely
2. Reopen VS Code
3. Open the notebook: `01b_Word_Level_Training.ipynb`
4. Click "Select Kernel" in the top right
5. Choose the Python 3.10.19 64-bit interpreter

### Step 6: Test the Model

Run the testing cells at the bottom of `01b_Word_Level_Training.ipynb`:
- Cell: "Install required packages"
- Cell: "Load the pre-trained model"
- Cell: "Function to test any audio file"
- Cell: "Test with sample data"

## 🎯 Alternative: Use Anaconda (Easier)

If you prefer a more robust environment:

1. Download Anaconda: https://www.anaconda.com/download
2. Install Anaconda (64-bit)
3. Open Anaconda Prompt
4. Create environment:
   ```
   conda create -n ser python=3.10
   conda activate ser
   cd c:\Users\LOQ\Documents\GitHub\Speech-Emotion-Recognition-TinyML
   pip install -r requirements.txt
   ```
5. In VS Code, select the `ser` conda environment as your kernel

## ✅ After Installation

Once you have 64-bit Python with TensorFlow installed, you can:

1. **Test the pre-trained model** - Run the cells in `01b_Word_Level_Training.ipynb`
2. **Use the test script** - Run `python test_pretrained_model.py --demo`
3. **Train on custom words** - Follow the word-level training guide

## 🆘 Need Help?

If you run into issues:
1. Make sure you downloaded the **installer (.exe)**, not the source code
2. Make sure you checked "Add Python to PATH" during installation
3. Close and reopen all terminals/VS Code after installation
4. Try running `where python` to see which Python is being used
