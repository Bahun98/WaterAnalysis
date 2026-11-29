"""Excel workbook and map of the ranked list (called by rank_pieces.py)."""
import matplotlib
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BAND_NAMES = ["0-5 %", "5-10 %", "10-20 %", "20-30 %"]
REST = "30-100 %"
COLORS = {"0-5 %": "#B30000", "5-10 %": "#E34A33", "10-20 %": "#FC8D59", "20-30 %": "#FDD49E", REST: "#C5CAD3"}


def _style(ws, widths, header_fill="DAE8FC"):
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor=header_fill)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def write_workbook(out, cut, found, auc_surveyed, path):
    recorded = out["ndff_status"] == "NDFF record of a target plant"
    pooled = out["network_band"].isin(BAND_NAMES[:3])
    within = out["band_within_kind"].isin(BAND_NAMES[:3])
    tocheck = out[(pooled | within) & ~recorded].copy()
    tocheck["selected_by"] = np.where(pooled[tocheck.index] & within[tocheck.index], "both rules",
                                      np.where(pooled[tocheck.index], "pooled ranking", "within-kind ranking"))
    tocheck = tocheck[["rank", "piece_id", "selected_by", "score", "network_band", "band_within_kind", "kind_label", "board", "width_class",
                       "size_m", "effort_m", "ndff_status", "block_id", "pieces_represented", "lon", "lat", "x_rd", "y_rd"]]
    blocks = (out.assign(tc=((pooled | within) & ~recorded)).groupby("block_id")
              .agg(pieces_scored=("piece_id", "size"), pieces_to_check=("tc", "sum"), pieces_with_target_record=("ndff_status", lambda s: int((s == "NDFF record of a target plant").sum())))
              .reset_index().sort_values("pieces_to_check", ascending=False))
    about = [
        ["What this is", "A ranking of water pieces by how likely they are to hold one of the three target plants (Hydrocotyle ranunculoides, Ludwigia, Crassula helmsii), from Sentinel-2 monthly values and the size and type of the piece. It is a screening aid for deciding where to check first. It does not confirm a plant, and a low rank does not mean the plant is absent."],
        ["Model", "Random forest on the monthly series (April to October, 17 bands and indices, median over 2018 to 2025) plus size and type of the piece. Trained on NDFF positive pieces against a random background sample of the water network (the setting of SQ3; SQ4 found no better label variant)."],
        ["Scoring", "Every piece is scored by a model that did not see its 5 km block (5 block folds). Scores are only comparable inside this list."],
        ["Score", "Share of forest trees voting for the plant. Use it only to order pieces."],
        ["Bands", "network_band: the effort band of the piece when the whole water network is ranked by score. 0-5 % holds the highest-ranked pieces that together make up the first 5 % of the network effort, 5-10 % the next 5 %, then 10-20 %, 20-30 % and the rest (30-100 %). Effort is ditch length in metres, or 4 times the square root of the area for areas. Random background pieces count for the pieces they stand for (pieces_represented), so cumulative percentages describe the water network, not the 6,511 listed pieces."],
        ["Within-kind band", "band_within_kind: the same bands, taken inside ditches and inside areas separately. The SQ5 audit showed that the pooled ranking spends most of its effort on areas and finds few narrow ditches; the within-kind band checks ditches too. The sheet 'To check' lists the pieces in the first three bands (0-20 %) by either rule that have no NDFF record of a target plant."],
        ["How well it works", f"On these block-held-out scores the ranking finds {found[0]:.2f}, {found[1]:.2f}, {found[2]:.2f} and {found[3]:.2f} of the recorded positives in the first 5, 10, 20 and 30 % of the effort (random order: 0.05, 0.10, 0.20, 0.30). Among pieces that observers surveyed, it ranks positives above negatives only about as often as a coin flip (AUC {auc_surveyed:.2f}), so part of the gain over random reflects where observers have been and the structure of the piece. See the SQ3, SQ4 and SQ5 reports."],
        ["Known weak spots", "Narrow ditches (3 m or less) are found much less often than ponds and lakes. NDFF records are presence-only and observer-driven. Only the 6,511 pieces with monthly satellite data are listed; the other 110,767 pieces of the network have no score yet."],
        ["Use", "Decision support. The planner decides. Keep a small random sample of low-ranked pieces in each season's checks so misses can be seen. Do not trigger an action from the ranking alone."],
        ["NDFF column", "ndff_status is derived from NDFF records. Check the NDFF licence before sharing the list outside the team, and drop that column if needed."],
        ["Columns", "rank (1 = most likely), piece_id (water unit of the data preparation), kind_label (line or area), width_class (m), size_m (width of a line, square root of area), effort_m, block_id (5 km block), pieces_represented, lon and lat (WGS84), x_rd and y_rd (RD New, EPSG:28992), pdok_id (TOP10NL id)."],
    ]
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(about, columns=["Topic", "Note"]).to_excel(xw, sheet_name="About", index=False)
        tocheck.to_excel(xw, sheet_name="To check", index=False)
        out.to_excel(xw, sheet_name="Ranked list", index=False)
        blocks.to_excel(xw, sheet_name="Per block", index=False)
        ws = xw.sheets["About"]
        ws.column_dimensions["A"].width = 20
        ws.column_dimensions["B"].width = 130
        for row in ws.iter_rows(min_row=1):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        for c in ws[1]:
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="DAE8FC")
        _style(xw.sheets["To check"], [8, 11, 20, 8, 11, 14, 28, 12, 10, 9, 10, 30, 8, 10, 10, 10, 11, 11])
        _style(xw.sheets["Ranked list"], [8, 11, 8, 11, 10, 10, 14, 28, 14, 12, 10, 9, 9, 10, 10, 10, 8, 10, 30, 10, 10, 11, 11, 38])
        _style(xw.sheets["Per block"], [10, 14, 14, 20])
        xw.sheets["Per block"].freeze_panes = "B2"
    print(f"workbook: {path} ({len(tocheck)} pieces to check)")


def write_map(out, water, path):
    plt.rcParams["font.family"] = "Liberation Sans"
    fig, ax = plt.subplots(figsize=(9, 8.2), dpi=200)
    ax.scatter(water["x_rd"] / 1000, water["y_rd"] / 1000, s=0.15, c="#E3E6EB", linewidths=0, zorder=1)
    sizes = {REST: 4, "20-30 %": 7, "10-20 %": 10, "5-10 %": 15, "0-5 %": 22}
    for name in [REST, "20-30 %", "10-20 %", "5-10 %", "0-5 %"]:
        d = out[out["network_band"] == name]
        ax.scatter(d["x_rd"] / 1000, d["y_rd"] / 1000, s=sizes[name], c=COLORS[name], linewidths=0.2, edgecolors="white", zorder=2 + sizes[name] / 10,
                   label=f"{name} of network effort ({len(d)} pieces)")
    ax.set_aspect("equal")
    ax.set_xlabel("RD New east (km)")
    ax.set_ylabel("RD New north (km)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Ranked water pieces with monthly Sentinel-2 data (block-held-out scores)\nGrey dots: all 115,109 water pieces of De Dommel and Aa en Maas.\nDense clusters are where NDFF records exist, so most of the labelled pieces lie there", fontsize=10.5, loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, title="Effort band (cumulative share of network effort)", title_fontsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    print("map:", path)
