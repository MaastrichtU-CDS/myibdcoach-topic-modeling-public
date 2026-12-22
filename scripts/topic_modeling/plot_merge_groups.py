#!/usr/bin/env python3
"""
Review material for the manual topic merging, for a clinician.

Draws the topic dendrogram of the RobBERT base model (151 topics) with every
merge group from make_merge_plan.py marked: hue = theme (7 themes), a shaded band
plus the group name = one merged group, grey = topic that stays on its own.
A group that is split over several places in the tree shows up as several bands
with the same name; those are the manual decisions to check.

Outputs (results/robbert_merged/review/):
  merge_groups_dendrogram.png / .pdf   the coloured tree
  merge_groups_review.pdf              tree + one table per theme (printable)
  merge_groups_review.xlsx             one row per topic, with columns for the reviewer
  merged_topics_overview.csv / .xlsx   the topics of the merged model: theme, group,
                                       base topics, size, Dutch and draft English words

Topic words are those of the final (outlier-reduced) model, the same as in the
labelling sheets; English words are draft translations. No sentence text is used.

  python scripts/topic_modeling/plot_merge_groups.py
"""
import argparse
import json
import os
import textwrap
from ast import literal_eval

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgb
from scipy.cluster.hierarchy import dendrogram

# Theme of every merge group (follows the section comments in make_merge_plan.py)
THEMES = {
    "Greetings & sign-offs": ["greetings_thanks", "general_signoffs"],
    "Symptoms": ["cold_symptoms", "abdominal_complaints", "perianal_complaints",
                 "toilet_and_stool", "complaint_changes"],
    "Tests & results": ["stool_blood_test_procedure", "quantoncal_app", "calprotectin_results",
                        "test_result_inquiry", "periodic_check", "lab_forms"],
    "Disease & medication": ["ibd_disease", "biological_infusion", "stelara_injection",
                             "humira_simponi_injection", "corticosteroids", "general_medication",
                             "enemas_rectal_foam", "suppositories", "pharmacy_prescriptions"],
    "Procedures": ["endoscopic_examination", "endoscopy_preparation", "endoscopy_scheduling",
                   "surgery"],
    "Care contacts": ["doctor_contact", "outpatient_appointments", "planning_timing",
                      "telephone_contact"],
    "Daily life & conversation": ["work_disease_management", "eating_drinking", "how_it_is_going",
                                  "mistakes", "advice_and_options"],
}
# Categorical slots 1-7 of the validated default palette (dataviz skill), in fixed order
THEME_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
# Topics that are NOT merged: theme and short description, keyed by BASE topic number
# (stable across reruns of the merge).
# Themes follow the clinician's review of 4 Dec 2026: the clinician placed 26 single topics in a
# theme, proposed an "Administrative" theme (3, 121, 139) and left the other 18 without a theme
# ("they do not really fit into one group"). The theme proposed on 3 Dec is kept as a comment
# where it differs. Descriptions marked (C) are the clinician's.
NO_THEME = "No theme"
EXTRA_THEMES = {"Administrative": "#ec4647", NO_THEME: "#9c9c9c"}   # slot 8; grey
UNMERGED = {
    # Symptoms
    11: ("Symptoms", "Fatigue and sleep"),
    53: ("Symptoms", "Pain (general)"),
    59: ("Symptoms", "Joint pain"),
    71: ("Symptoms", "Feeling well or unwell"),                 # was Daily life & conversation
    83: ("Symptoms", "Weight change"),
    92: ("Symptoms", "Skin complaints (itch, rash)"),
    105: ("Symptoms", "Headache, dizziness and nausea"),        # (C)
    145: ("Symptoms", "Back pain"),
    149: ("Symptoms", "Red, itchy or swollen spot"),
    # Tests & results
    8: ("Tests & results", "Home tests / self-tests"),
    109: ("Tests & results", "Drug levels (trough levels)"),
    129: ("Tests & results", "COVID-19 infection and testing"),  # was Other health conditions
    # Disease & medication (the clinician includes comorbidities: 94, 108, 117)
    40: ("Disease & medication", "Antibiotics and infections (e.g. bladder infection)"),
    56: ("Disease & medication", "Analgesics"),                  # (C)
    64: ("Disease & medication", "Iron deficiency and iron therapy"),
    90: ("Disease & medication",
         "Medication names and doses (acid inhibitors, sulfasalazine, mesalazine)"),
    94: ("Disease & medication", "Urinary tract, kidneys, gallbladder and liver"),  # was Other health
    103: ("Disease & medication", "Supplements and laxatives"),  # (C)
    108: ("Disease & medication", "Eye problems"),               # was Other health conditions
    117: ("Disease & medication", "Dentist, mouth and teeth"),   # was Other health conditions
    128: ("Disease & medication", "Azathioprine"),
    # Procedures
    47: ("Procedures", "MRI and CT scans"),
    # Daily life & conversation
    29: ("Daily life & conversation", "Travel and holidays"),
    # Administrative (new theme proposed by the clinician)
    3: ("Administrative", "Mail and messages sent or received"),
    121: ("Administrative", "Change of contact details"),
    139: ("Administrative", "Attachments and photos"),
    # No theme
    23: (NO_THEME, "Vaccinations"),                              # was Disease & medication
    60: (NO_THEME, "Vitamins and supplements"),  # was Disease & medication
    136: (NO_THEME, "Ointments, creams and drops"),              # was Disease & medication
    104: (NO_THEME, "Hospital admission and emergency care"),    # was Care contacts
    110: (NO_THEME, "Appointment invitations and confirmations"),  # was Care contacts
    137: (NO_THEME, "Follow-up (check-up) appointments"),        # was Care contacts
    63: (NO_THEME, "Asking a question"),                         # was Daily life & conversation
    86: (NO_THEME, "Questions to discuss"),                      # was Daily life & conversation
    95: (NO_THEME, "Worries and concerns"),                      # was Daily life & conversation
    133: (NO_THEME, "Having heard news"),                        # was Daily life & conversation
    144: (NO_THEME, "Apologies"),                                # was Daily life & conversation
    39: (NO_THEME, "Pregnancy"),                                 # was Other health conditions
    81: (NO_THEME, "Dermatology referral"),                      # was Other health conditions
    84: (NO_THEME, "Heart and lungs"),                           # was Other health conditions
    131: (NO_THEME, "Rheumatology"),                             # was Other health conditions
    89: (NO_THEME, "Letters and referral letters"),              # was Administrative & practical
    97: (NO_THEME, "Insurance and applications"),                # was Administrative & practical
    107: (NO_THEME, "Log-in, account and notifications"),        # was Administrative & practical
}
# Merged groups whose description the clinician changed (4 Dec 2026)
CLINICIAN_GROUP_LABELS = {
    "calprotectin_results": "Fecal calprotectin results",
    "lab_forms": "Lab forms / forms in general",
}
CLINICIAN_SINGLE = {56, 103, 105}
GREY, INK, INK2 = "#9c9c9c", "#1f1f1f", "#5f5f5f"
REVIEW_NOTE = "reviewed by a clinician"   # --config: "review_note"
# Groups marked "check" in make_merge_plan.py
CHECK_NOTES = {
    "general_signoffs": "far apart in the tree; is topic 32 (sign-off + phone/fax/referral) a sign-off?",
    "abdominal_complaints": "topic 42 sits in the 'pain' branch",
    "complaint_changes": "check topic 41",
    "suppositories": "topic 46 (Pentasa granulate is oral)",
    "endoscopic_examination": "check topics 24 and 72",
    "advice_and_options": "topics 45/31 are about waiting / being informed",
}


def tint(color, amount):
    r, g, b = to_rgb(color)
    return (1 - amount * (1 - r), 1 - amount * (1 - g), 1 - amount * (1 - b))


GROUP_LABELS = {
    "greetings_thanks": "Greetings and thanks",
    "general_signoffs": "General sign-offs",
    "complaint_changes": "Changes in complaints (better/worse, duration)",
    "stool_blood_test_procedure": "Stool and blood tests (procedure)",
    "quantoncal_app": "QuantOnCal app (calprotectin home test)",
    "test_result_inquiry": "Test result inquiries",
    "periodic_check": "Periodic check (IBD coach questionnaire)",
    "ibd_disease": "IBD (Crohn's disease, ulcerative colitis)",
    "biological_infusion": "Biological infusions (infliximab, vedolizumab)",
    "stelara_injection": "Stelara (ustekinumab) injections",
    "humira_simponi_injection": "Humira/Simponi injections",
    "enemas_rectal_foam": "Enemas and rectal foam",
    "pharmacy_prescriptions": "Pharmacy and prescriptions",
    "endoscopic_examination": "Endoscopic examination",
    "doctor_contact": "Doctor consultations (GP, gastroenterologist)",
    "planning_timing": "Planning and timing",
    "work_disease_management": "Work and coping with the disease",
    "eating_drinking": "Eating and drinking",
    "mistakes": "Things that went wrong",
}


def pretty(name):
    if name in CLINICIAN_GROUP_LABELS:
        return CLINICIAN_GROUP_LABELS[name]
    return GROUP_LABELS.get(name, name.replace("_", " ").capitalize())


def linkage_from_hierarchy(hier, n_leaves):
    """BERTopic hierarchical_topics() table -> scipy linkage matrix."""
    hier = hier.sort_values("Parent_ID").reset_index(drop=True)
    if not (hier["Parent_ID"] == np.arange(n_leaves, n_leaves + len(hier))).all():
        raise ValueError("Parent IDs are not n_leaves, n_leaves+1, ...")
    size = {i: 1 for i in range(n_leaves)}
    rows = []
    for _, r in hier.iterrows():
        a, b = int(r["Child_Left_ID"]), int(r["Child_Right_ID"])
        size[int(r["Parent_ID"])] = size[a] + size[b]
        rows.append([a, b, float(r["Distance"]), size[a] + size[b]])
    return np.array(rows)


def load(args):
    groups = json.load(open(args.groups))
    themed = [g for gs in THEMES.values() for g in gs]
    if sorted(themed) != sorted(groups):
        raise ValueError(f"THEMES and {args.groups} differ: "
                         f"{sorted(set(themed) ^ set(groups))}")
    topics = pd.read_csv(args.topics)
    topics = topics[topics["Topic"] != -1].set_index("Topic")
    words_nl = topics["Representation"].map(lambda s: literal_eval(s) if isinstance(s, str) else [])
    info = pd.DataFrame({
        "n_sentences": topics["Count"],
        "n_messages": topics.get("Messages"),
        "words_nl": words_nl.map(lambda w: ", ".join(w)),          # all top words (10)
        "words_en": topics.get("Top_words_EN_draft", pd.Series(index=topics.index, dtype=str))
                          .fillna("").map(lambda s: ", ".join(s.split(", ")[:6])),
    })
    group_of = {t: g for g, ts in groups.items() for t in ts}
    theme_of = {g: th for th, gs in THEMES.items() for g in gs}
    info["group"] = info.index.map(group_of)
    info["theme"] = info["group"].map(theme_of)
    single = info["group"].isna()
    missing = sorted(set(info.index[single]) - set(UNMERGED))
    extra = sorted(set(UNMERGED) - set(info.index[single]))
    if missing or extra:
        raise ValueError(f"UNMERGED does not match the single topics: missing {missing}, "
                         f"merged or unknown {extra}")
    info.loc[single, "theme"] = [UNMERGED[t][0] for t in info.index[single]]
    info["description"] = [pretty(g) if isinstance(g, str) else UNMERGED[t][1]
                           for t, g in info["group"].items()]
    hier = pd.read_csv(args.hierarchy)
    return groups, info, hier


def draw_tree(info, hier, groups, tree_note=""):
    n = len(info)
    Z = linkage_from_hierarchy(hier, n)
    theme_color = {**dict(zip(THEMES, THEME_COLORS)), **EXTRA_THEMES}
    leaf_color = {t: theme_color[th] for t, th in info["theme"].items()}

    # colour a branch when all topics below it are in the same group
    members = {i: {i} for i in range(n)}
    for k, (a, b, _, _) in enumerate(Z):
        members[n + k] = members[int(a)] | members[int(b)]

    def link_color(node):
        gs = {info.at[t, "group"] if isinstance(info.at[t, "group"], str) else f"_{t}"
              for t in members[node]}
        if len(gs) == 1 and not next(iter(gs)).startswith("_"):
            return leaf_color[next(iter(members[node]))]
        return "#c8c8c8"

    row_h = 0.2
    fig_h = n * row_h + 2.0
    tree_w, left_in = 4.7, 0.2                        # inches: tree width, left margin
    # width of the label area from the longest row "nnn  word, word, ..." (monospace 7.4 pt)
    char_w = 7.4 * 0.6 / 72 / tree_w                  # one character in axes units
    words_w = max(len(f"{t:>3}  " + info.at[t, "words_nl"]) for t in info.index) * char_w
    label_x = 1.01
    group_x = label_x + 0.014 + words_w + 0.16        # 0.16: gap + sentence counts
    fig_w = left_in + tree_w * (group_x + 1.0) + 0.3
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    d = dendrogram(Z, orientation="left", no_labels=True, link_color_func=link_color, ax=ax,
                   distance_sort=False)
    order = d["leaves"][::-1]                    # top to bottom as drawn
    ypos = {leaf: 5 + 10 * i for i, leaf in enumerate(d["leaves"])}
    xmax = Z[:, 2].max()
    ax.set_xlim(xmax * 1.02, 0)
    ax.set_ylim(0, 10 * n)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c8c8c8")
    ax.tick_params(axis="x", colors=INK2, labelsize=8)
    ax.set_yticks([])
    ax.set_xlabel("Distance between topics (BERTopic hierarchy, cosine on c-TF-IDF)",
                  color=INK2, fontsize=9)

    # label area to the right of the tree (axes fraction)
    trans = ax.get_yaxis_transform()
    # runs of consecutive leaves with the same group -> one band each
    runs, cur = [], None
    for leaf in d["leaves"]:
        g = info.at[leaf, "group"]
        key = g if isinstance(g, str) else None
        if cur and cur[0] == key and key is not None:
            cur[1].append(leaf)
        else:
            cur = [key, [leaf]]
            runs.append(cur)
    split_groups = {g for g in groups if sum(1 for r in runs if r[0] == g) > 1}
    for g, leaves in runs:
        if g is None:
            continue
        col = leaf_color[leaves[0]]
        y0, y1 = ypos[leaves[0]] - 5, ypos[leaves[-1]] + 5
        band = plt.Rectangle((label_x - 0.005, y0 + 0.6), group_x - label_x + 0.98, y1 - y0 - 1.2,
                             transform=trans, clip_on=False, facecolor=tint(col, 0.16),
                             edgecolor=col, linewidth=0.9, zorder=0)
        ax.add_patch(band)
        flag = "  ⚠ split" if g in split_groups else ""
        ax.text(group_x + 0.02, (y0 + y1) / 2, f"{pretty(g)} ({len(groups[g])}){flag}",
                transform=trans, va="center", ha="left", fontsize=8.2, color=INK,
                fontweight="bold")
    for leaf in d["leaves"]:
        r = info.loc[leaf]
        y = ypos[leaf]
        ax.scatter([label_x + 0.004], [y], transform=trans, s=22, marker="s",
                   color=leaf_color[leaf], clip_on=False, zorder=3, linewidths=0)
        txt = f"{leaf:>3}  " + r["words_nl"]
        ax.text(label_x + 0.014, y, txt, transform=trans, va="center", ha="left",
                fontsize=7.4, color=INK if isinstance(r["group"], str) else INK2,
                family="DejaVu Sans Mono")
        ax.text(group_x - 0.015, y, f"{int(r['n_sentences']):,}", transform=trans,
                va="center", ha="right", fontsize=7.4, color=INK2)
        if not isinstance(r["group"], str):
            ax.text(group_x + 0.02, y, textwrap.shorten(r["description"], 52, placeholder="…"),
                    transform=trans, va="center", ha="left", fontsize=7.4, color=INK2,
                    style="italic")
    top = 10 * n + 4
    for x, h, ha in [(label_x + 0.014, "Topic  Dutch top words (final model, top 10)", "left"),
                     (group_x - 0.015, "Sentences", "right"),
                     (group_x + 0.02, "Merged group (no. of topics) / single topic", "left")]:
        ax.text(x, top, h, transform=trans, va="bottom", ha=ha, fontsize=8.5, color=INK,
                fontweight="bold", clip_on=False)

    handles = [plt.Line2D([], [], marker="s", ls="", color=c, markersize=8, label=t)
               for t, c in theme_color.items()]
    fig.legend(handles=handles, loc="upper left", ncol=9, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.005, 1 - 0.85 / fig_h), handletextpad=0.3, columnspacing=1.6)
    n_merged = sum(len(v) for v in groups.values())
    fig.suptitle(f"Merging of the {n} RobBERT topics into {n - n_merged + len(groups)}: "
                 f"{n_merged} topics in {len(groups)} groups{tree_note}\n(colour = theme, band = "
                 f"one merged group, no band = single topic; {REVIEW_NOTE})", x=0.01,
                 ha="left",
                 va="top", y=1 - 0.15 / fig_h, fontsize=13, color=INK, fontweight="bold",
                 linespacing=1.3)
    if split_groups:
        fig.text(0.01, 0.12 / fig_h,
             "\u26a0 split: the topics of this merged group are not adjacent in the dendrogram "
             "(they were merged by theme); the group is shown as several bands with the same name.",
             ha="left", va="bottom", fontsize=9.5, color=INK)
    fig.subplots_adjust(left=left_in / fig_w, right=(left_in + tree_w) / fig_w,
                        top=1 - 1.55 / fig_h, bottom=0.8 / fig_h)
    return fig, order, split_groups


def table_pages(info, groups, split_groups):
    """One printable page per theme: its merged groups with their topics, then its single topics."""
    pages = []
    theme_color = {**dict(zip(THEMES, THEME_COLORS)), **EXTRA_THEMES}
    for theme, col in theme_color.items():
        gnames = THEMES.get(theme, [])
        single = info[info["group"].isna() & (info["theme"] == theme)] \
            .sort_values("n_sentences", ascending=False)
        rows, styles = [], []
        for g in gnames:
            note = CHECK_NOTES.get(g, "")
            if g in split_groups:
                note = ("split over the tree; " + note).rstrip("; ")
            rows.append([pretty(g), "", f"{int(info.loc[groups[g], 'n_sentences'].sum()):,}",
                         f"→ 1 topic ({len(groups[g])} merged)", textwrap.shorten(note, 62, placeholder="…")])
            styles.append("group")
            for t in sorted(groups[g], key=lambda t: -info.at[t, "n_sentences"]):
                r = info.loc[t]
                rows.append(["", str(t), f"{int(r['n_sentences']):,}",
                             textwrap.shorten(r["words_nl"], 54, placeholder="…"),
                             textwrap.shorten(r["words_en"], 54, placeholder="…")])
                styles.append("topic")
        if len(single):
            rows.append(["Single topics (not merged)", "", "", "", ""])
            styles.append("head")
            for t, r in single.iterrows():
                rows.append([textwrap.shorten(r["description"], 34, placeholder="…"), str(t),
                             f"{int(r['n_sentences']):,}",
                             textwrap.shorten(r["words_nl"], 54, placeholder="…"),
                             textwrap.shorten(r["words_en"], 54, placeholder="…")])
                styles.append("single")
        h = 0.26 * len(rows) + 1.3
        fig, ax = plt.subplots(figsize=(14, max(h, 3)))
        ax.axis("off")
        tb = ax.table(cellText=rows, colLabels=["Merged group / description", "Topic", "Sentences",
                                                "Dutch top words", "English (draft) / note"],
                      colWidths=[0.22, 0.05, 0.07, 0.33, 0.33], loc="upper left",
                      cellLoc="left")
        tb.auto_set_font_size(False)
        tb.set_fontsize(8)
        tb.scale(1, 1.25)
        for (i, j), cell in tb.get_celld().items():
            cell.set_edgecolor("#dddddd")
            if i == 0:
                cell.set_text_props(fontweight="bold", color=INK)
                cell.set_facecolor("#f2f2f2")
            elif styles[i - 1] == "group":
                cell.set_facecolor(tint(col, 0.22))
                cell.set_text_props(fontweight="bold" if j < 4 else "normal",
                                    color=INK, style="italic" if j == 4 else "normal")
            elif styles[i - 1] == "head":
                cell.set_facecolor("#f2f2f2")
                cell.set_text_props(fontweight="bold", color=INK)
        parts = []
        if gnames:
            parts.append(f"{len(gnames)} merged groups")
        if len(single):
            parts.append(f"{len(single)} single topics")
        ax.set_title(f"{theme}: " + ", ".join(parts), loc="left", fontsize=12,
                     fontweight="bold", color=INK)
        ax.text(-0.004, 1.0, "■", transform=ax.transAxes, color=col, fontsize=15,
                ha="right", va="bottom")
        pages.append(fig)
    return pages


def write_excel(info, groups, order, split_groups, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    theme_color = {**dict(zip(THEMES, THEME_COLORS)), **EXTRA_THEMES}
    rows = []
    for theme, gnames in THEMES.items():
        for g in gnames:
            for t in sorted(groups[g], key=lambda t: -info.at[t, "n_sentences"]):
                rows.append((theme, g, t))
    rows += [(info.at[t, "theme"], None, t) for t in order
             if not isinstance(info.at[t, "group"], str)]

    wb = Workbook()
    ws = wb.active
    ws.title = "Merge review"
    head = ["Theme", "Merged group", "Group note", "Topic", "Sentences", "Messages",
            "Dutch top words", "English (draft)",
            "Agree? (yes / no / unsure)", "Better group (name) or 'own topic'", "Comment"]
    ws.append(head)
    for theme, g, t in rows:
        r = info.loc[t]
        note = CHECK_NOTES.get(g, "") if g else ""
        if g in split_groups:
            note = ("split over the tree; " + note).rstrip("; ")
        ws.append([theme, pretty(g) if g else f"— ({info.at[t, 'description']})", note, int(t), int(r["n_sentences"]),
                   int(r["n_messages"]) if pd.notna(r["n_messages"]) else None,
                   r["words_nl"], r["words_en"], "", "", ""])
        fill_col = theme_color.get(theme, GREY)
        light = "".join(f"{int(255 * c):02X}" for c in tint(fill_col, 0.18))
        for c in ws[ws.max_row][:8]:
            c.fill = PatternFill("solid", fgColor=light)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="EDEDED")
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for col, w in zip("ABCDEFGHIJK", [20, 24, 34, 7, 10, 10, 48, 48, 14, 26, 40]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = ws.dimensions
    dv = DataValidation(type="list", formula1='"yes,no,unsure"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"I2:I{ws.max_row}")

    gs = wb.create_sheet("Groups")
    gs.append(["Theme", "Merged group", "Topics", "Sentences", "Note",
               "Agree with this group as a whole? (yes / no / unsure)", "Comment"])
    for theme, gnames in THEMES.items():
        for g in gnames:
            gs.append([theme, pretty(g), ", ".join(map(str, groups[g])),
                       int(info.loc[groups[g], "n_sentences"].sum()),
                       ("split over the tree; " if g in split_groups else "")
                       + CHECK_NOTES.get(g, ""), "", ""])
    for c in gs[1]:
        c.font = Font(bold=True)
    for col, w in zip("ABCDEFG", [24, 28, 26, 10, 50, 22, 40]):
        gs.column_dimensions[col].width = w

    hs = wb.create_sheet("How to review")
    for line in [
        f"Review of the proposed topic merging ({len(info)} topics -> "
        f"{len(info) - sum(len(m) for m in groups.values()) + len(groups)}).",
        "Each topic is a cluster of message sentences, described by its most typical words.",
        "Sheet 'Merge review': one row per topic, grouped by proposed merged group.",
        "  Agree?  yes = belongs in this group; no = should not be merged here; unsure.",
        "  Better group: name of another group, or 'own topic' to keep it separate.",
        "  Rows under 'Not merged' are kept separate; name a group if one should join it.",
        "Sheet 'Groups': your overall verdict per group.",
        "Rows marked 'split over the tree' were grouped manually although the algorithm",
        "placed them apart; please look at these first, and at the notes in column C.",
        "English words are draft machine/dictionary translations; the Dutch words are leading.",
        "The figure merge_groups_dendrogram.pdf shows the same groups in the topic tree.",
    ]:
        hs.append([line])
    hs.column_dimensions["A"].width = 100
    wb.move_sheet(hs, offset=-2)
    wb.save(path)


def word_dictionary(paths):
    """Dutch -> English word dictionary from the draft translations in the labelling sheets."""
    d = {}
    for path in paths:
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if "Top_words_EN_draft" not in df:
            continue
        for rep, en in zip(df["Representation"], df["Top_words_EN_draft"].fillna("")):
            nl = literal_eval(rep) if isinstance(rep, str) else []
            en = en.split(", ")
            if len(en) != len(nl):      # a translation contained a comma: alignment unknown
                continue
            for w_nl, w_en in zip(nl, en):
                if w_en and not w_en.startswith("<"):
                    d.setdefault(w_nl, w_en)
    return d


def write_overview(info, groups, args):
    """One row per topic of the merged model (78): where it comes from and what it is about."""
    final = pd.read_csv(args.merged_topics)
    final = final[final["Topic"] != -1]
    mapping = pd.read_csv(args.mapping)
    mapping = mapping[mapping["base_topic"] != -1]
    members = mapping.groupby("merged_topic")["base_topic"].apply(sorted)
    group_of = {t: g for g, ts in groups.items() for t in ts}
    theme_of = {g: th for th, gs in THEMES.items() for g in gs}
    dictionary = word_dictionary([args.topics, args.topics.replace("robbert_", "qwen3_")])
    total = final["Count"].sum()
    rows = []
    for _, r in final.iterrows():
        base = members.get(r["Topic"], [])
        gs = {group_of.get(t) for t in base}
        g = next(iter(gs)) if len(gs) == 1 else None
        if len(gs) > 1 or (g is None and len(base) > 1):
            raise ValueError(f"Merged topic {r['Topic']} does not match the merge groups: {base}")
        words = literal_eval(r["Representation"])[:8]
        if g:
            theme, description, basis = theme_of[g], pretty(g), "Merged group"
            by_clinician = g in CLINICIAN_GROUP_LABELS
        else:
            if base[0] not in UNMERGED:
                raise ValueError(f"Base topic {base[0]} is not merged and has no entry in UNMERGED")
            (theme, description), basis = UNMERGED[base[0]], "Single topic"
            by_clinician = base[0] in CLINICIAN_SINGLE
        rows.append({
            "Merged_topic": int(r["Topic"]),
            "Theme": theme,
            "Topic_description": description,
            "Type": basis,
            "Description_source": "clinician" if by_clinician else "authors (approved by clinician)",
            "N_base_topics": len(base),
            "Base_topics": ", ".join(map(str, base)),
            "Sentences": int(r["Count"]),
            "Sentences_pct": round(100 * r["Count"] / total, 2),
            "Messages": int(r["Messages"]) if "Messages" in r and pd.notna(r["Messages"]) else None,
            "Dutch_top_words": ", ".join(words),
            "English_draft": ", ".join(dictionary.get(w, f"<{w}>") for w in words),
            "Base_topic_words": " | ".join(f"{t}: " + ", ".join(info.at[t, "words_nl"].split(", ")[:4])
                                         for t in base) if len(base) > 1 else "",
        })
    ov = pd.DataFrame(rows)
    used = set(ov.loc[ov["N_base_topics"] == 1, "Merged_topic"])
    unknown = set(UNMERGED) - {members[t][0] for t in used}
    if unknown:
        raise ValueError(f"UNMERGED lists base topics that are merged: {sorted(unknown)}")
    theme_order = {t: i for i, t in enumerate(list(THEMES) + list(EXTRA_THEMES))}
    ov["_t"] = ov["Theme"].map(theme_order)
    ov["_m"] = (ov["N_base_topics"] == 1).astype(int)
    ov = ov.sort_values(["_t", "_m", "Sentences"], ascending=[True, True, False]) \
           .drop(columns=["_t", "_m"]).reset_index(drop=True)
    csv_path = os.path.join(args.output_dir, "merged_topics_overview.csv")
    ov.to_csv(csv_path, index=False)

    from openpyxl.styles import Alignment, Font, PatternFill
    xlsx_path = os.path.join(args.output_dir, "merged_topics_overview.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
        ov.to_excel(xw, sheet_name="Merged topics", index=False)
        summ = (ov.groupby("Theme", sort=False)
                  .agg(Topics=("Merged_topic", "size"),
                       Merged_groups=("N_base_topics", lambda x: (x > 1).sum()),
                       Single_topics=("N_base_topics", lambda x: (x == 1).sum()),
                       Base_topics=("N_base_topics", "sum"), Sentences=("Sentences", "sum")))
        summ["Sentences_pct"] = (100 * summ["Sentences"] / total).round(1)
        summ.reset_index().to_excel(xw, sheet_name="By theme", index=False)
        ws = xw.sheets["Merged topics"]
        theme_color = {**dict(zip(THEMES, THEME_COLORS)), **EXTRA_THEMES}
        n_info = ov.columns.get_loc("Base_topic_words") + 1
        for row in ws.iter_rows(min_row=2):
            col = theme_color.get(row[1].value, GREY)
            light = "".join(f"{int(255 * c):02X}" for c in tint(col, 0.18))
            for c in row[:n_info]:
                c.fill = PatternFill("solid", fgColor=light)
            for c in row:
                c.alignment = Alignment(vertical="top", wrap_text=True)
        for c in ws[1]:
            c.font = Font(bold=True)
            c.alignment = Alignment(vertical="top", wrap_text=True)
        widths = {"Merged_topic": 8, "Theme": 20, "Topic_description": 30, "Type": 14,
                  "Description_source": 18,
                  "Merged_group": 22, "N_base_topics": 8, "Base_topics": 16, "Sentences": 10,
                  "Sentences_pct": 9, "Messages": 9, "Dutch_top_words": 44, "English_draft": 44,
                  "Base_topic_words": 60}
        from openpyxl.utils import get_column_letter
        for i, name in enumerate(ov.columns, start=1):
            ws.column_dimensions[get_column_letter(i)].width = widths.get(name, 24)
        ws.freeze_panes = "D2"
        ws.auto_filter.ref = ws.dimensions
        xw.sheets["By theme"].column_dimensions["A"].width = 28
        hs = xw.book.create_sheet("About", 0)
        for line in [
            f"Overview of the {len(ov)} topics after merging (151 -> {len(ov)}). Each topic is a",
            "cluster of sentences from patient messages, described by its most typical words.",
            "",
            "Type = 'Merged group': several original topics were combined (see Base_topic_words).",
            "Type = 'Single topic': not merged.",
            "",
            "Merge groups, themes and descriptions were reviewed by a clinician on 4 Dec 2026.",
            "Description_source = 'clinician': description proposed by the clinician.",
            f"Theme '{NO_THEME}': single topics the clinician did not place in a theme.",
            "",
            "The Dutch words are leading: the English words are draft word-for-word",
            "translations (words in <...> are untranslated).",
            "Sheet 'By theme' gives the number of topics and sentences per theme.",
        ]:
            hs.append([line])
        hs.column_dimensions["A"].width = 95
    print(f"Merged-model overview: {len(ov)} topics -> {xlsx_path}")
    return ov


def apply_config(path, topics_path):
    """Replace the theme / label settings of this script by those in a JSON config."""
    global THEMES, UNMERGED, GROUP_LABELS, CLINICIAN_GROUP_LABELS, CLINICIAN_SINGLE, CHECK_NOTES
    global REVIEW_NOTE
    cfg = json.load(open(path))
    REVIEW_NOTE = cfg.get("review_note", REVIEW_NOTE)
    THEMES = cfg["themes"]
    GROUP_LABELS = cfg.get("group_labels", {})
    CLINICIAN_GROUP_LABELS, CLINICIAN_SINGLE = {}, set()
    CHECK_NOTES = cfg.get("check_notes", {})
    labels = pd.read_csv(topics_path).set_index("Topic")["Interpretation_Label"]
    grouped = {t for ts in cfg["groups"].values() for t in ts}
    single_themes = {int(t): th for t, th in cfg.get("single_themes", {}).items()}
    UNMERGED = {int(t): (single_themes.get(int(t), NO_THEME), labels[t])
                for t in labels.index if t != -1 and t not in grouped}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--groups", default="results/robbert_merged/robbert_merge_groups.json")
    p.add_argument("--hierarchy", default="results/robbert_merged/robbert_hierarchy.csv")
    p.add_argument("--topics", default="results/robbert/robbert_final_topic_info_labeled.csv",
                   help="Topic table with Representation (and Top_words_EN_draft, Messages).")
    p.add_argument("--merged-topics", default="results/robbert_merged/robbert_final_topic_info.csv")
    p.add_argument("--mapping", default="results/robbert_merged/robbert_topic_mapping.csv")
    p.add_argument("--output-dir", default="results/robbert_merged/review")
    p.add_argument("--no-overview", action="store_true",
                   help="Only the dendrogram and review sheets (before the merge is run).")
    p.add_argument("--tree-note", default="; tree of the model after outlier reassignment",
                   help="Extra text for the title, e.g. which model the tree is built on.")
    p.add_argument("--config", default="results/robbert_merged/merge_config.json",
                   help="JSON with themes, group_labels, single_themes (and optional "
                        "check_notes) instead of the settings in this script; single topics "
                        "are then described by Interpretation_Label from --topics. "
                        "--config '' uses the settings in this script (previous submission).")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if args.config:
        apply_config(args.config, args.topics)

    groups, info, hier = load(args)
    fig, order, split_groups = draw_tree(info, hier, groups, args.tree_note)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.output_dir, f"merge_groups_dendrogram.{ext}"), dpi=200,
                    bbox_inches="tight", pad_inches=0.2)
    with PdfPages(os.path.join(args.output_dir, "merge_groups_review.pdf")) as pdf:
        pdf.savefig(fig, bbox_inches="tight", pad_inches=0.2)
        for page in table_pages(info, groups, split_groups):
            pdf.savefig(page, bbox_inches="tight", pad_inches=0.3)
            plt.close(page)
    plt.close(fig)
    write_excel(info, groups, order, split_groups,
                os.path.join(args.output_dir, "merge_groups_review.xlsx"))
    if args.no_overview:
        print("Merged-model overview skipped (--no-overview).")
    else:
        write_overview(info, groups, args)
    print(f"{len(groups)} groups ({sum(map(len, groups.values()))} topics); split over the tree: "
          f"{sorted(split_groups)}\nSaved to {args.output_dir}/")


if __name__ == "__main__":
    main()
