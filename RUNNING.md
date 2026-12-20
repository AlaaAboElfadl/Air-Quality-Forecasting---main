# How to Run the Project

Follow these simple steps to run the Air Quality Forecasting Dashboard.

### 1. Download the Project

Clone the repository from GitHub:

```bash
git clone https://github.com/AlaaAboElfadl/Air-Quality-Forecasting---main.git
cd Air-Quality-Forecasting---main
```

### 2. Download Model Files

Make sure Git LFS is installed, then run:

```bash
git lfs pull
```

### 3. Install Dependencies

Open the project folder in VS Code, then run:

```bash
pip install -r requirements.txt
```

### 4. Run the Dashboard

Run this command in the terminal:

```bash
streamlit run app/app.py
```

### 5. Open the Dashboard

The dashboard will open automatically in your browser.

If it doesn't, visit:

`http://localhost:8501`

---

**Requirements:**
- Python must be installed.
- Git and Git LFS must be installed.

**Troubleshooting**
- **Python not found:** Make sure Python is installed and added to PATH.
- **Missing modules:** Run `pip install -r requirements.txt` again.
- **Missing model files:** Run `git lfs pull`.
- **Port already in use:** Stop the other running Streamlit application or use another available port.

---

**You're all set! Enjoy exploring the Air Quality Forecasting Dashboard.**