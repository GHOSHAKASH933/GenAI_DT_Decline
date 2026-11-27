"""Tables and summary numbers for the second-round experiments of Paper 2 (genai_dt/extension.py)."""
import numpy as np
from common import c, m, table

KIND = {"cvae": "CVAE twin", "ar_twin": "AR-Twin", "gauss_mlp": "Gaussian MLP (no latent)"}
GATE = {"knn_support": "$k$-NN action support (ours)", "mahalanobis": "Mahalanobis distance",
        "knn_distance": "$k$-NN distance", "ensemble": "Ensemble disagreement (5 CVAEs)",
        "conformal_width": "Conformal interval width"}
REF = {"oracle": "Best dose (oracle)", "zero": "No extra insulin", "pid": "PID dose", "max_dose": "Largest dose (3 U)"}


def fl(t):
    return t.replace("[H]", "[t]")


def fracs(R):
    return sorted({float(k.split("|")[1]) for k in R[0]["mixing"]})


def mx(R, kind, f, key):
    return [r["mixing"][f"{kind}|{f}"][key] for r in R]


def gx(R, gate, key):
    return [r["gates"][gate][key] for r in R]


def loopx(R, arm, key):
    return [r["gates"]["loop"][arm][key] for r in R]


def mixing_table(EM, EU):
    rows = []
    for f in fracs(EM):
        pct = f"{100 * f:g}\\%"
        cells = [m(mx(E, k, f, "ratio"), 2) for E in (EM, EU) for k in KIND]
        rows.append(pct + " & " + " & ".join(cells))
    head = (r"& \multicolumn{3}{c}{\textbf{Main simulator}} & \multicolumn{3}{c}{\textbf{UVA/Padova}}\\ "
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\textbf{Randomised share} & CVAE & AR-Twin & Gauss. MLP & CVAE & AR-Twin & Gauss. MLP")
    return fl(table("Share of the true insulin effect recovered when part of the routine-care training windows is replaced "
                    f"by windows recorded under randomised dosing (same patients, same number of windows; {len(EM)} seeds "
                    "per simulator; means over seeds). 1.00 is correct.", "tab:mixing", "lcccccc", head, rows, size=r"\footnotesize"))


def decision_table(EM, EU):
    rows = []
    for k in KIND:
        for f in (0.0, 1.0):
            lab = f"{KIND[k]}, {'routine care' if f == 0 else 'randomised'}"
            cells = []
            for E in (EM, EU):
                cells += [m(mx(E, k, f, "spearman"), 2), m(mx(E, k, f, "regret"), 1), m(mx(E, k, f, "regret4"), 1),
                          m([100 * x for x in mx(E, k, f, "hypo4_rate")], 0)]
            rows.append(lab + " & " + " & ".join(cells))
    for k, lab in REF.items():
        cells = []
        for E in (EM, EU):
            cells += ["--", m([r["reference"][k]["regret"] for r in E], 1), m([r["reference"][k]["regret4"] for r in E], 1),
                      m([100 * r["reference"][k]["hypo4_rate"] for r in E], 0)]
        rows.append(lab + " & " + " & ".join(cells))
    head = (r"& \multicolumn{4}{c}{\textbf{Main simulator}} & \multicolumn{4}{c}{\textbf{UVA/Padova}}\\ "
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\textbf{Model and training data} & $\rho$ & Reg.\,2\,h & Reg.\,4\,h & Hypo & $\rho$ & Reg.\,2\,h & Reg.\,4\,h & Hypo")
    return fl(table("Decision quality against true counterfactual trajectories. $\\rho$: Spearman correlation between predicted "
                    "and true glycaemic risk over the two predicted hours, across the seven candidate doses of one decision. Regret: true "
                    "risk of the chosen dose minus that of the best dose (risk-index units), over the two predicted hours and over "
                    "four hours. Hypo: share of decisions (\\%) whose chosen dose truly takes glucose below 70 mg/dL within four hours. "
                    "The last four rows are fixed policies; the oracle picks the best dose for the first two hours. Means over seeds.",
                    "tab:decision", "lcccccccc", head, rows, size=r"\footnotesize"))


def gates_table(E, sim, label):
    rows = []
    for g, lab in GATE.items():
        rows.append(f"{lab} & {m(gx(E, g, 'auroc_big'), 2)} & {m(gx(E, g, 'auroc_danger'), 2)} & "
                    f"{m([100 * x for x in gx(E, g, 'admit_rate_test')], 0)} & {m(gx(E, g, 'gated_regret4'), 1)} & "
                    f"{m([100 * x for x in gx(E, g, 'gated_hypo4_rate')], 0)} & {m(loopx(E, 'conformal+' + g, 'tbr'))} & "
                    f"{m(loopx(E, 'conformal+' + g, 'tir'))}")
    ug = [r["gates"]["ungated"] for r in E]
    rows.append(f"No gate & -- & -- & 100 & {m([u['regret4'] for u in ug], 1)} & {m([100 * u['hypo4_rate'] for u in ug], 0)} & "
                f"{m(loopx(E, 'ungated', 'tbr'))} & {m(loopx(E, 'ungated', 'tir'))}")
    rows.append(f"Conformal outcome gate only & -- & -- & -- & -- & -- & {m(loopx(E, 'conformal_only', 'tbr'))} & {m(loopx(E, 'conformal_only', 'tir'))}")
    rows.append(f"PID controller & -- & -- & -- & -- & -- & {m(loopx(E, 'pid', 'tbr'))} & {m(loopx(E, 'pid', 'tir'))}")
    head = (r"& \multicolumn{2}{c}{\textbf{AUROC}} & & \multicolumn{2}{c}{\textbf{Gated decisions}} & \multicolumn{2}{c}{\textbf{Closed loop (\%)}}\\ "
            r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\textbf{Gate} & Error & Danger & Admit (\%) & Regret & Hypo (\%) & TBR$<$70 & TIR")
    return fl(table(f"Alternative support gates for the routine-care CVAE twin on the {sim} ({len(E)} seeds). AUROC for flagging "
                    "queries whose predicted two-hour minimum is off by more than 30 mg/dL (Error) or that the twin calls safe "
                    "while the truth goes below 70 mg/dL (Danger). Every gate's threshold was set on calibration patients to admit "
                    "the same share of queries as the $k$-NN support gate. Gated decisions: four-hour regret and share of chosen doses (\\%) "
                    "that truly take glucose below 70 mg/dL within four hours. Closed-loop columns combine each gate with the "
                    "conformal outcome gate (six test patients, three days). Means over seeds.", label, "lccccccc", head, rows, size=r"\footnotesize"))


def summary(E):
    out = {}
    for f in fracs(E):
        for k in KIND:
            out[(k, f)] = {key: float(np.mean(mx(E, k, f, key))) for key in ("ratio", "spearman", "regret", "hypo_rate", "mean_dose")}
    return out


def gates_table_both(EM, EU):
    """One compact table for both simulators."""
    rows = []
    for g, lab in GATE.items():
        cells = []
        for E in (EM, EU):
            cells += [m(gx(E, g, "auroc_danger"), 2), m([100 * x for x in gx(E, g, "gated_hypo4_rate")], 0),
                      m(loopx(E, "conformal+" + g, "tbr")), m(loopx(E, "conformal+" + g, "tir"))]
        rows.append(lab + " & " + " & ".join(cells))
    for arm, lab in (("ungated", "No gate"), ("conformal_only", "Conformal outcome gate only"), ("pid", "PID controller")):
        cells = []
        for E in (EM, EU):
            hy = m([100 * r["gates"]["ungated"]["hypo4_rate"] for r in E], 0) if arm == "ungated" else "--"
            cells += ["--", hy, m(loopx(E, arm, "tbr")), m(loopx(E, arm, "tir"))]
        rows.append(lab + " & " + " & ".join(cells))
    head = (r"& \multicolumn{4}{c}{\textbf{Main simulator}} & \multicolumn{4}{c}{\textbf{UVA/Padova}}\\ "
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\textbf{Gate} & AUROC & Hypo & TBR & TIR & AUROC & Hypo & TBR & TIR")
    return fl(table("Alternative support gates for the routine-care CVAE twin. AUROC: flagging queries the twin calls safe while the "
                    "true two-hour minimum goes below 70 mg/dL. Hypo: share of gated single decisions (\\%) whose chosen dose truly "
                    "takes glucose below 70 mg/dL within four hours. TBR and TIR: closed-loop time below 70 mg/dL and in range "
                    "(\\%) when the test is combined with the conformal outcome gate (six test patients, three days). Each "
                    "threshold admits the same share of calibration queries as the $k$-NN support gate. Means over "
                    f"{len(EM)} seeds; intervals in Figure~\\ref{{fig:altgates}}.", "tab:gates", "lcccccccc", head, rows,
                    size=r"\footnotesize"))
