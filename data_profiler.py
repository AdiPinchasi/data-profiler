"""
═══════════════════════════════════════════════════════════════
  DATA PROFILER  —  Column Explorer for Machine Learning
  Supports: CSV, TSV, TXT, JSONL, Parquet, Feather, HDF5, NPY
═══════════════════════════════════════════════════════════════
  Requirements:  pip install pandas matplotlib scipy numpy
  Optional:      pip install pyarrow h5py   (for Parquet/Feather/HDF5)
"""

import os
import sys
import warnings
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy import stats

warnings.filterwarnings("ignore")

# ─── Optional heavy-weight loaders ────────────────────────────
try:
    import pyarrow  # noqa
    HAS_ARROW = True
except ImportError:
    HAS_ARROW = False

try:
    import h5py  # noqa
    HAS_H5 = True
except ImportError:
    HAS_H5 = False

# ══════════════════════════════════════════════════════════════
#  COLOUR PALETTE
# ══════════════════════════════════════════════════════════════
BG        = "#0f1117"
PANEL     = "#1a1d27"
ACCENT    = "#5c6ef8"
ACCENT2   = "#f85c8a"
TEXT      = "#e8eaf6"
SUBTEXT   = "#9e9eb8"
GREEN     = "#4caf90"
ORANGE    = "#f5a623"
BORDER    = "#2a2d3e"
HOVER     = "#23273a"

PLOT_BG   = "#12141e"
GRID_COL  = "#1e2130"

# ══════════════════════════════════════════════════════════════
#  FILE LOADER
# ══════════════════════════════════════════════════════════════

def load_file(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()

    if ext == ".csv":
        return pd.read_csv(path)

    if ext in (".tsv", ".tab"):
        return pd.read_csv(path, sep="\t")

    if ext == ".txt":
        # try common delimiters
        for sep in [",", "\t", "|", ";", " "]:
            try:
                df = pd.read_csv(path, sep=sep)
                if df.shape[1] > 1:
                    return df
            except Exception:
                pass
        return pd.read_csv(path)  # fallback

    if ext in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)

    if ext == ".json":
        return pd.read_json(path)

    if ext == ".parquet":
        if not HAS_ARROW:
            raise ImportError("pyarrow not installed. Run: pip install pyarrow")
        return pd.read_parquet(path)

    if ext in (".feather", ".arrow"):
        if not HAS_ARROW:
            raise ImportError("pyarrow not installed. Run: pip install pyarrow")
        return pd.read_feather(path)

    if ext in (".h5", ".hdf5"):
        if not HAS_H5:
            raise ImportError("h5py not installed. Run: pip install h5py")
        with pd.HDFStore(path, "r") as store:
            key = store.keys()[0]
            return store[key]

    if ext in (".npy", ".npz"):
        data = np.load(path, allow_pickle=True)
        if ext == ".npz":
            # use first array
            arr = data[list(data.files)[0]]
        else:
            arr = data
        if arr.ndim == 1:
            return pd.DataFrame(arr, columns=["value"])
        return pd.DataFrame(arr)

    if ext in (".xlsx", ".xls", ".ods"):
        return pd.read_excel(path)

    raise ValueError(f"Unsupported file extension: {ext}")


# ══════════════════════════════════════════════════════════════
#  STATS ENGINE
# ══════════════════════════════════════════════════════════════

def compute_stats(series: pd.Series) -> dict:
    s = series.dropna()
    result = {
        "dtype":       str(series.dtype),
        "total":       len(series),
        "missing":     int(series.isna().sum()),
        "missing_pct": series.isna().mean() * 100,
        "unique":      int(series.nunique()),
    }

    if pd.api.types.is_numeric_dtype(series):
        result.update({
            "mean":    s.mean(),
            "median":  s.median(),
            "mode":    s.mode().iloc[0] if len(s.mode()) else np.nan,
            "std":     s.std(),
            "var":     s.var(),
            "min":     s.min(),
            "max":     s.max(),
            "range":   s.max() - s.min(),
            "q05":     s.quantile(0.05),
            "q25":     s.quantile(0.25),
            "q50":     s.quantile(0.50),
            "q75":     s.quantile(0.75),
            "q95":     s.quantile(0.95),
            "iqr":     s.quantile(0.75) - s.quantile(0.25),
            "skew":    float(s.skew()),
            "kurt":    float(s.kurtosis()),
            "cv":      (s.std() / s.mean() * 100) if s.mean() != 0 else np.nan,
        })
        iqr = result["iqr"]
        lo  = result["q25"] - 1.5 * iqr
        hi  = result["q75"] + 1.5 * iqr
        result["outliers"] = int(((s < lo) | (s > hi)).sum())
        result["col_type"] = "numeric"

    elif pd.api.types.is_datetime64_any_dtype(series):
        result.update({
            "min":  str(s.min()),
            "max":  str(s.max()),
            "col_type": "datetime",
        })
    else:
        result.update({
            "mode":      s.mode().iloc[0] if len(s.mode()) else "",
            "top_vals":  s.value_counts().head(10).to_dict(),
            "col_type":  "categorical",
        })

    return result


# ══════════════════════════════════════════════════════════════
#  PLOTTING
# ══════════════════════════════════════════════════════════════

def style_ax(ax, title=""):
    ax.set_facecolor(PLOT_BG)
    ax.tick_params(colors=SUBTEXT, labelsize=8)
    ax.spines[:].set_color(BORDER)
    ax.xaxis.label.set_color(SUBTEXT)
    ax.yaxis.label.set_color(SUBTEXT)
    if title:
        ax.set_title(title, color=TEXT, fontsize=9, pad=6)
    ax.grid(True, color=GRID_COL, linewidth=0.5, linestyle="--")


def plot_numeric(fig, series, st):
    s = series.dropna()
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.45)

    # 1 ── Histogram + KDE
    ax1 = fig.add_subplot(gs[0, :2])
    n, bins, patches = ax1.hist(s, bins="auto", color=ACCENT, alpha=0.75,
                                edgecolor=BORDER, linewidth=0.4)
    ax1b = ax1.twinx()
    kde_x = np.linspace(s.min(), s.max(), 400)
    try:
        kde = stats.gaussian_kde(s)
        ax1b.plot(kde_x, kde(kde_x), color=ACCENT2, lw=1.8, label="KDE")
        ax1b.set_ylabel("Density", color=SUBTEXT, fontsize=7)
        ax1b.tick_params(colors=SUBTEXT, labelsize=7)
        ax1b.spines[:].set_color(BORDER)
    except Exception:
        pass
    ax1.axvline(st["mean"],   color=ORANGE, lw=1.4, linestyle="--", label=f"Mean {st['mean']:.2f}")
    ax1.axvline(st["median"], color=GREEN,  lw=1.4, linestyle=":",  label=f"Median {st['median']:.2f}")
    ax1.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)
    style_ax(ax1, "Histogram + KDE")
    ax1.set_xlabel("Value"); ax1.set_ylabel("Count")

    # 2 ── Box Plot
    ax2 = fig.add_subplot(gs[0, 2])
    bp = ax2.boxplot(s, patch_artist=True, vert=True,
                     medianprops=dict(color=ACCENT2, lw=2),
                     boxprops=dict(facecolor=ACCENT, alpha=0.6, color=ACCENT),
                     whiskerprops=dict(color=TEXT), capprops=dict(color=TEXT),
                     flierprops=dict(marker="o", color=ORANGE, alpha=0.4, markersize=3))
    style_ax(ax2, "Box Plot")
    ax2.set_xticklabels([""])
    ax2.set_ylabel("Value")

    # 3 ── Violin Plot
    ax3 = fig.add_subplot(gs[1, 0])
    try:
        vp = ax3.violinplot(s, showmedians=True)
        for pc in vp["bodies"]:
            pc.set_facecolor(ACCENT)
            pc.set_alpha(0.6)
        vp["cmedians"].set_color(ACCENT2)
        for k in ("cbars", "cmins", "cmaxes"):
            if k in vp:
                vp[k].set_color(TEXT)
    except Exception:
        ax3.text(0.5, 0.5, "Violin N/A", ha="center", va="center", color=SUBTEXT)
    style_ax(ax3, "Violin Plot")
    ax3.set_xticks([])

    # 4 ── ECDF
    ax4 = fig.add_subplot(gs[1, 1])
    xs = np.sort(s)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    ax4.plot(xs, ys, color=GREEN, lw=1.8)
    ax4.axhline(0.25, color=SUBTEXT, lw=0.8, linestyle=":", alpha=0.7)
    ax4.axhline(0.50, color=ACCENT2, lw=0.8, linestyle=":")
    ax4.axhline(0.75, color=SUBTEXT, lw=0.8, linestyle=":", alpha=0.7)
    style_ax(ax4, "ECDF")
    ax4.set_xlabel("Value"); ax4.set_ylabel("Cumulative %")

    # 5 ── QQ Plot
    ax5 = fig.add_subplot(gs[1, 2])
    try:
        (osm, osr), (slope, intercept, _) = stats.probplot(s, dist="norm")
        ax5.scatter(osm, osr, color=ACCENT, s=6, alpha=0.6)
        line_x = np.array([min(osm), max(osm)])
        ax5.plot(line_x, slope * line_x + intercept, color=ACCENT2, lw=1.5)
    except Exception:
        ax5.text(0.5, 0.5, "QQ N/A", ha="center", va="center", color=SUBTEXT)
    style_ax(ax5, "QQ Plot (Normality)")
    ax5.set_xlabel("Theoretical Quantiles")
    ax5.set_ylabel("Sample Quantiles")

    # 6 ── Percentile Bar
    ax6 = fig.add_subplot(gs[2, :2])
    pcts  = [5, 25, 50, 75, 95]
    vals  = [st["q05"], st["q25"], st["q50"], st["q75"], st["q95"]]
    colors = [ACCENT, GREEN, ACCENT2, GREEN, ACCENT]
    bars  = ax6.bar([f"P{p}" for p in pcts], vals, color=colors, alpha=0.8, edgecolor=BORDER)
    for bar, v in zip(bars, vals):
        ax6.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{v:.2f}", ha="center", va="bottom", color=TEXT, fontsize=7)
    style_ax(ax6, "Percentile Distribution")
    ax6.set_ylabel("Value")

    # 7 ── Stats Card (text)
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis("off")
    skew_label = ("→ Normal" if abs(st["skew"]) < 0.5
                  else ("→ Right Skew" if st["skew"] > 0 else "→ Left Skew"))
    lines = [
        ("Mean",     f"{st['mean']:.4f}"),
        ("Median",   f"{st['median']:.4f}"),
        ("Std Dev",  f"{st['std']:.4f}"),
        ("Variance", f"{st['var']:.4f}"),
        ("IQR",      f"{st['iqr']:.4f}"),
        ("Skewness", f"{st['skew']:.3f}  {skew_label}"),
        ("Kurtosis", f"{st['kurt']:.3f}"),
        ("CV %",     f"{st['cv']:.1f}%" if not np.isnan(st['cv']) else "N/A"),
        ("Outliers", f"{st['outliers']}"),
        ("Missing",  f"{st['missing']}  ({st['missing_pct']:.1f}%)"),
    ]
    y = 0.97
    for label, val in lines:
        ax7.text(0.02, y, label, color=SUBTEXT, fontsize=7.5, transform=ax7.transAxes, va="top")
        ax7.text(0.98, y, val,   color=TEXT,    fontsize=7.5, transform=ax7.transAxes, va="top", ha="right")
        y -= 0.095
    ax7.set_facecolor(PLOT_BG)
    ax7.set_title("Summary Stats", color=TEXT, fontsize=9)
    for sp in ax7.spines.values():
        sp.set_color(BORDER)


def plot_categorical(fig, series, st):
    top = pd.Series(st["top_vals"])
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.5, wspace=0.45)

    # 1 ── Bar chart
    ax1 = fig.add_subplot(gs[0, :])
    colors = plt.cm.cool(np.linspace(0.2, 0.9, len(top)))
    bars = ax1.barh(top.index[::-1].astype(str), top.values[::-1],
                    color=colors, edgecolor=BORDER, linewidth=0.4)
    for bar, v in zip(bars, top.values[::-1]):
        ax1.text(bar.get_width() + top.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{v:,}", va="center", color=TEXT, fontsize=7)
    style_ax(ax1, "Top Categories (Count)")
    ax1.set_xlabel("Count")

    # 2 ── Pie chart
    ax2 = fig.add_subplot(gs[1, 0])
    top5 = top.head(5)
    other = top.sum() - top5.sum()
    pie_vals  = list(top5.values)
    pie_labels = [str(x)[:12] for x in top5.index]
    if other > 0:
        pie_vals.append(other); pie_labels.append("Other")
    ax2.pie(pie_vals, labels=pie_labels, autopct="%1.1f%%",
            colors=plt.cm.cool(np.linspace(0.1, 0.95, len(pie_vals))),
            textprops={"color": TEXT, "fontsize": 7},
            wedgeprops={"edgecolor": BORDER, "linewidth": 0.5})
    ax2.set_title("Proportion (top 5 + Other)", color=TEXT, fontsize=9)
    ax2.set_facecolor(PLOT_BG)

    # 3 ── Stats card
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    ax3.set_facecolor(PLOT_BG)
    for sp in ax3.spines.values(): sp.set_color(BORDER)
    lines = [
        ("Type",      "Categorical"),
        ("Total",     f"{st['total']:,}"),
        ("Unique",    f"{st['unique']:,}"),
        ("Missing",   f"{st['missing']}  ({st['missing_pct']:.1f}%)"),
        ("Mode",      str(st.get("mode",""))[:18]),
        ("Top Count", f"{list(st['top_vals'].values())[0]:,}" if st['top_vals'] else "—"),
    ]
    y = 0.95
    for label, val in lines:
        ax3.text(0.02, y, label, color=SUBTEXT, fontsize=8, transform=ax3.transAxes, va="top")
        ax3.text(0.98, y, val,   color=TEXT,    fontsize=8, transform=ax3.transAxes, va="top", ha="right")
        y -= 0.13
    ax3.set_title("Summary Stats", color=TEXT, fontsize=9)


def plot_datetime(fig, series, st):
    ax = fig.add_subplot(111)
    counts = series.dropna().dt.to_period("M").value_counts().sort_index()
    xs = [str(p) for p in counts.index]
    ax.fill_between(range(len(xs)), counts.values, color=ACCENT, alpha=0.5)
    ax.plot(range(len(xs)), counts.values, color=ACCENT2, lw=1.8)
    step = max(1, len(xs) // 12)
    ax.set_xticks(range(0, len(xs), step))
    ax.set_xticklabels(xs[::step], rotation=30, ha="right", fontsize=7)
    style_ax(ax, "Records over Time (by Month)")
    ax.set_ylabel("Count")


# ══════════════════════════════════════════════════════════════
#  MAIN GUI
# ══════════════════════════════════════════════════════════════

class DataProfilerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("🔬 Data Profiler — ML Column Explorer")
        self.configure(bg=BG)
        self.state("zoomed") if sys.platform == "win32" else self.attributes("-zoomed", True)
        self.df: pd.DataFrame | None = None
        self._build_ui()

    # ── Layout ──────────────────────────────────────────────
    def _build_ui(self):
        # ── TOP BAR ──
        top = tk.Frame(self, bg=PANEL, pady=8, padx=12)
        top.pack(fill="x", side="top")

        tk.Label(top, text="🔬 DATA PROFILER", font=("Segoe UI", 14, "bold"),
                 bg=PANEL, fg=ACCENT).pack(side="left")

        self.lbl_file = tk.Label(top, text="No file loaded", font=("Segoe UI", 9),
                                 bg=PANEL, fg=SUBTEXT)
        self.lbl_file.pack(side="left", padx=20)

        # File format badges
        for fmt in ["CSV", "TSV", "TXT", "JSONL", "Parquet", "Feather", "HDF5", "NPY"]:
            tk.Label(top, text=fmt, font=("Segoe UI", 7, "bold"),
                     bg=BORDER, fg=SUBTEXT, padx=4, pady=2, relief="flat").pack(side="left", padx=2)

        btn_open = tk.Button(top, text="📂  Open File", font=("Segoe UI", 9, "bold"),
                             bg=ACCENT, fg="white", relief="flat", padx=12, pady=4,
                             cursor="hand2", command=self.open_file)
        btn_open.pack(side="right", padx=4)

        # ── BODY ──
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        # Left panel
        left = tk.Frame(body, bg=PANEL, width=220)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        tk.Label(left, text="COLUMNS", font=("Segoe UI", 8, "bold"),
                 bg=PANEL, fg=SUBTEXT).pack(anchor="w", padx=12, pady=(14, 4))

        self.col_search_var = tk.StringVar()
        self.col_search_var.trace_add("write", self._filter_columns)
        search = tk.Entry(left, textvariable=self.col_search_var,
                          bg=HOVER, fg=TEXT, insertbackground=TEXT,
                          relief="flat", font=("Segoe UI", 9))
        search.pack(fill="x", padx=10, pady=(0, 6), ipady=4)
        search.insert(0, "🔍  Search column...")
        search.bind("<FocusIn>",  lambda e: search.delete(0, "end") if "🔍" in search.get() else None)
        search.bind("<FocusOut>", lambda e: (search.insert(0, "🔍  Search column...") if not search.get() else None))

        self.col_list = tk.Listbox(left, bg=PANEL, fg=TEXT, selectbackground=ACCENT,
                                   selectforeground="white", relief="flat",
                                   font=("Segoe UI", 9), activestyle="none",
                                   borderwidth=0, highlightthickness=0)
        self.col_list.pack(fill="both", expand=True, padx=4)
        self.col_list.bind("<<ListboxSelect>>", self.on_column_select)

        scroll = tk.Scrollbar(left, command=self.col_list.yview, bg=BORDER)
        scroll.pack(side="right", fill="y")
        self.col_list.config(yscrollcommand=scroll.set)

        # Info bar at bottom of left
        self.info_bar = tk.Label(left, text="", font=("Segoe UI", 7), bg=PANEL, fg=SUBTEXT,
                                 wraplength=200, justify="left")
        self.info_bar.pack(padx=10, pady=8, anchor="w")

        # Right area
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        # Column type badge + name
        self.hdr_frame = tk.Frame(right, bg=BG)
        self.hdr_frame.pack(fill="x", padx=16, pady=(10, 0))

        self.lbl_col_name = tk.Label(self.hdr_frame, text="Select a column to begin →",
                                     font=("Segoe UI", 13, "bold"), bg=BG, fg=TEXT)
        self.lbl_col_name.pack(side="left")

        self.lbl_col_type = tk.Label(self.hdr_frame, text="",
                                     font=("Segoe UI", 8, "bold"), bg=ACCENT, fg="white",
                                     padx=6, pady=2)
        self.lbl_col_type.pack(side="left", padx=8)

        # Canvas area
        self.canvas_frame = tk.Frame(right, bg=BG)
        self.canvas_frame.pack(fill="both", expand=True, padx=8, pady=8)

        self._show_welcome()

    # ── Welcome screen ───────────────────────────────────────
    def _show_welcome(self):
        for w in self.canvas_frame.winfo_children():
            w.destroy()
        lbl = tk.Label(self.canvas_frame,
                        text="📂  Click 'Open File' to load a dataset\n\n"
                             "Supported: CSV · TSV · TXT · JSONL · Parquet · Feather · HDF5 · NPY",
                        font=("Segoe UI", 12), bg=BG, fg=SUBTEXT, justify="center")
        lbl.place(relx=0.5, rely=0.45, anchor="center")

    # ── Open file ───────────────────────────────────────────
    def open_file(self):
        ftypes = [
            ("All supported", "*.csv *.tsv *.txt *.jsonl *.ndjson *.json "
                              "*.parquet *.feather *.arrow *.h5 *.hdf5 *.npy *.npz *.xlsx *.xls"),
            ("CSV",           "*.csv"),
            ("TSV / TXT",     "*.tsv *.txt"),
            ("JSONL",         "*.jsonl *.ndjson *.json"),
            ("Parquet",       "*.parquet"),
            ("Feather/Arrow", "*.feather *.arrow"),
            ("HDF5",          "*.h5 *.hdf5"),
            ("NumPy",         "*.npy *.npz"),
            ("Excel",         "*.xlsx *.xls"),
        ]
        path = filedialog.askopenfilename(filetypes=ftypes)
        if not path:
            return
        try:
            self.df = load_file(path)
        except Exception as e:
            messagebox.showerror("Load Error", str(e))
            return

        fname = os.path.basename(path)
        rows, cols = self.df.shape
        self.lbl_file.config(
            text=f"📄 {fname}   |   {rows:,} rows  ×  {cols:,} cols",
            fg=GREEN)
        self._populate_columns()
        self._show_welcome()
        self.lbl_col_name.config(text="← Select a column")

    # ── Populate column list ─────────────────────────────────
    def _populate_columns(self):
        self.col_list.delete(0, "end")
        self._all_columns = list(self.df.columns)
        for col in self._all_columns:
            dtype = str(self.df[col].dtype)
            self.col_list.insert("end", f"  {col}  [{dtype}]")
        total   = len(self.df)
        n_num   = sum(pd.api.types.is_numeric_dtype(self.df[c]) for c in self.df.columns)
        n_cat   = len(self.df.columns) - n_num
        self.info_bar.config(
            text=f"{len(self.df.columns)} columns  |  {total:,} rows\n"
                 f"{n_num} numeric  ·  {n_cat} other")

    def _filter_columns(self, *_):
        if not hasattr(self, "col_list") or not hasattr(self, "_all_columns"):
            return
        query = self.col_search_var.get().replace("🔍  Search column...", "").strip().lower()
        self.col_list.delete(0, "end")
        for col in self._all_columns:
            if query in col.lower():
                dtype = str(self.df[col].dtype)
                self.col_list.insert("end", f"  {col}  [{dtype}]")

    # ── Column selected ──────────────────────────────────────
    def on_column_select(self, _event=None):
        sel = self.col_list.curselection()
        if not sel or self.df is None:
            return
        raw = self.col_list.get(sel[0])
        # strip "  col  [dtype]"
        col = raw.strip().split("  [")[0]
        if col not in self.df.columns:
            return
        self.plot_column(col)

    def plot_column(self, col: str):
        series = self.df[col]
        st     = compute_stats(series)
        ct     = st.get("col_type", "unknown")

        # Header update
        self.lbl_col_name.config(text=f"  {col}")
        type_colors = {"numeric": ACCENT, "categorical": ACCENT2, "datetime": GREEN}
        self.lbl_col_type.config(text=ct.upper(), bg=type_colors.get(ct, BORDER))

        # Clear canvas
        for w in self.canvas_frame.winfo_children():
            w.destroy()

        # Dark figure
        fig = plt.Figure(facecolor=PLOT_BG)

        if ct == "numeric":
            plot_numeric(fig, series, st)
        elif ct == "categorical":
            plot_categorical(fig, series, st)
        elif ct == "datetime":
            plot_datetime(fig, series, st)
        else:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, f"Column type '{ct}' not yet supported",
                    ha="center", va="center", color=SUBTEXT)
            style_ax(ax)

        fig.suptitle(f"Column: {col}", color=TEXT, fontsize=11, y=0.995)

        canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        toolbar_frame = tk.Frame(self.canvas_frame, bg=PANEL)
        toolbar_frame.pack(fill="x")
        toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
        toolbar.config(bg=PANEL)
        toolbar.update()


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = DataProfilerApp()
    app.mainloop()
