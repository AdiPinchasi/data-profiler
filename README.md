# 🔬 Data Profiler — ML Column Explorer

Made by  LLM model.
A desktop GUI application for exploring and profiling tabular datasets.  
Load any common data format and instantly visualize every column with statistics, distributions, and charts — all in a clean dark-themed interface.

---

## 📸 Features

### Numeric Columns
- **Histogram + KDE** — distribution shape with mean and median lines
- **Box Plot** — quartiles, whiskers, and outlier dots
- **Violin Plot** — KDE shape combined with quartile markers
- **ECDF** — cumulative distribution with Q1/Q2/Q3 lines
- **QQ Plot** — check normality against a theoretical distribution
- **Percentile Bar Chart** — P5, P25, P50, P75, P95
- **Stats Card** — mean, median, std, variance, IQR, skewness, kurtosis, CV%, outlier count, missing%

### Categorical Columns
- **Horizontal Bar Chart** — top 10 categories by count
- **Pie Chart** — proportions (top 5 + Other)
- **Stats Card** — unique count, mode, missing%

### Datetime Columns
- **Time-series Area Chart** — record counts aggregated by month

### General (all columns)
- Missing value count and percentage
- Data type detection
- Column search/filter sidebar

---

## 📁 Supported File Formats

| Format | Extension | Requires |
|--------|-----------|---------|
| CSV | `.csv` | — |
| TSV | `.tsv`, `.tab` | — |
| Plain Text | `.txt` | — |
| JSON Lines | `.jsonl`, `.ndjson` | — |
| JSON | `.json` | — |
| Parquet | `.parquet` | `pyarrow` |
| Feather / Arrow | `.feather`, `.arrow` | `pyarrow` |
| HDF5 | `.h5`, `.hdf5` | `h5py` |
| NumPy | `.npy`, `.npz` | — |
| Excel | `.xlsx`, `.xls` | `openpyxl` |

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/data-profiler.git
cd data-profiler
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
# Core (required)
pip install pandas matplotlib scipy numpy

# Full install (all formats supported)
pip install -r requirements.txt
```

### 4. Run the app
```bash
python data_profiler.py
```

---

## 🗂 Sample Data

Two sample datasets are included for testing:

| File | Format | Rows | Columns | Description |
|------|--------|------|---------|-------------|
| `sample_employees.csv` | CSV | 500 | 13 | Employee data with numeric, categorical, datetime, outliers & missing values |
| `sample_employees.jsonl` | JSONL | 500 | 13 | Same dataset in JSON Lines format |

### Column Overview

| Column | Type | Notes |
|--------|------|-------|
| `age` | Numeric | Normal distribution |
| `salary` | Numeric | Right-skewed (exponential), missing values |
| `daily_hours` | Numeric | Bimodal (two worker types) |
| `performance_score` | Numeric | Normal with injected outliers |
| `vacation_days` | Numeric | Uniform, missing values |
| `bugs_filed` | Numeric | Poisson / heavy right skew |
| `city` | Categorical | 7 cities, uneven proportions |
| `department` | Categorical | 7 departments |
| `education` | Categorical | 4 levels, missing values |
| `gender` | Categorical | 3 values, low cardinality |
| `remote_work` | Categorical | Binary Yes/No |
| `promoted` | Categorical | Imbalanced (85% No) |
| `hire_date` | Datetime | Timeline 2015–2023 |

---

## 📦 Parquet Sample Data

The profiler supports Parquet files natively. A good public test file:

```
https://github.com/Teradata/kylo/raw/master/samples/sample-data/parquet/userdata1.parquet
```

Download it and open with the profiler after installing `pyarrow`:
```bash
pip install pyarrow
```

---

## 🖥 Requirements

- Python 3.9+
- Tkinter (included with standard Python on Windows/macOS; on Linux: `sudo apt install python3-tk`)

---

## 📂 Project Structure

```
data-profiler/
│
├── data_profiler.py         # Main application
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── sample_employees.csv     # Sample dataset (CSV)
└── sample_employees.jsonl   # Sample dataset (JSONL)
```

---

## 🛠 How It Works

1. Click **📂 Open File** to load any supported file
2. The left sidebar lists all columns with their data types
3. Use the search box to filter columns by name
4. Click any column to render its full visualization dashboard
5. Use the matplotlib toolbar to zoom, pan, or save any chart as an image

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙏 Contributing

Pull requests welcome! Ideas for future features:
- Correlation matrix view across all columns
- Export full profile report as PDF or HTML
- Dark/light theme toggle
- Support for SQL database connections
