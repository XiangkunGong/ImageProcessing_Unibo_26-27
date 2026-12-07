This repository reproduces **arXiv:1201.5227v1**.

## Python Environment Setup

### Prerequisites
- Make sure **Python 3.11.7** (or a compatible Python 3.11.x version) is already installed on your system. You can check your version with:
macOS:
  ```bash
  python3 --version
  ```

  Windows:
  ```powershell
  python --version
  ```

### 1. Create and Activate a Virtual Environment

**macOS / Linux:**
```bash
python3 -m venv python_code/.venv
source python_code/.venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv python_code\.venv
.\python_code\.venv\Scripts\Activate.ps1
```

Once activated, your terminal prompt usually shows `(.venv)`.

### 2. Install Dependencies

With the virtual environment activated, run:
```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r python_code/requirements.txt
```
*(Or use `python -m pip install ...` on Windows if `python3` is not found.)*

### 3. Verify Installed Packages

You can check installed package versions using `pip show` or a quick Python check:

```bash
python3 -m pip show scikit-image
python3 -c "import cv2, numpy, skimage; print('cv2:', cv2.__version__, 'numpy:', numpy.__version__, 'skimage:', skimage.__version__)"
```

Versions shown in the output:

```bash
cv2: 5.1.0 numpy: 2.4.6 skimage: 0.26.0
```

### Introduction of Files

- `python_code/requirements.txt`: Lists the packages and version numbers used in the code files. Please add your packages and versions here when adding new code.

- `python_code/scikit-test.py`: A sample script using `scikit-image` (`skimage`) that showcases popular image binarization techniques. We can use it as a baseline check for our code.
> I think we can use this as a sanity check for our code.

- `python_code/XiangkunGong_binarization_paper.py`: A learning version of the paper's method for beginners. 

- `python_code/Untested_Code`: A folder containing basic binarization implementations that have not yet been tested.
