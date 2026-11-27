"""
UVA/Padova type 1 diabetes simulator (2008 model, 30 virtual patients), as
implemented in the open-source `simglucose` package (v0.2.11).

simglucose integrates the model with an adaptive solver and takes about 7 s
per patient-day. Here the same equations (copied from
simglucose.patient.t1dpatient.T1DPatient.model) are integrated with fixed-step
RK4 at 1-minute resolution in plain Python, about 40x faster. `validate()`
compares the two on identical inputs.

The module exposes the same interface as genai_dt.simulator, so the experiment
driver can switch simulators without other changes:
    build_cohort(seed, patients_per_site, n_days)  ->  list of records
    simulate_closed_loop(params, n_days, rng, controller, ...)
"""
from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CGM_PERIOD = 5
EAT_RATE = 5.0   # g/min, as in simglucose


def _param_dir():
    import simglucose
    return os.path.join(os.path.dirname(simglucose.__file__), "params")


_PARAMS = None
_QUEST = None


def _tables():
    global _PARAMS, _QUEST
    if _PARAMS is None:
        _PARAMS = pd.read_csv(os.path.join(_param_dir(), "vpatient_params.csv"))
        _QUEST = pd.read_csv(os.path.join(_param_dir(), "Quest.csv"))
    return _PARAMS, _QUEST


PATIENTS = [f"{g}#{i:03d}" for g in ("adolescent", "adult", "child") for i in range(1, 11)]


@dataclass
class UVAParams:
    name: str
    site: str
    p: dict                    # model parameters
    x0: list                   # initial state (13)
    CR: float                  # carbohydrate ratio (g/U), from Quest.csv
    CF: float                  # correction factor (mg/dL per U), from Quest.csv
    basal_rate: float          # U/min
    true_s_ins: float = 0.0    # measured 2-h glucose fall per U (mg/dL)
    meal_scale: float = 1.0
    vmx_scale: np.ndarray | None = field(default=None, repr=False)


def load_patient(name):
    P, Q = _tables()
    row = P[P.Name == name].iloc[0].to_dict()
    q = Q[Q.Name == name].iloc[0]
    x0 = [float(row[f"x0_{k:>2}"]) for k in range(1, 14)]
    basal = row["u2ss"] * row["BW"] / 6000.0
    site = name.split("#")[0]
    meal_scale = {"child": 0.55, "adolescent": 0.85, "adult": 1.0}[site]
    return UVAParams(name=name, site=site, p=row, x0=x0, CR=float(q.CR), CF=float(q.CF),
                     basal_rate=float(basal), meal_scale=meal_scale)


# ---------------------------------------------------------------- dynamics

def _deriv(x, cho, ins, p, last_Qsto, last_food, vmx_mult):
    """Right-hand side of the UVA/Padova 2008 model (simglucose v0.2.11)."""
    d = cho * 1000.0
    insulin = ins * 6000.0 / p["BW"]
    qsto = x[0] + x[1]
    Dbar = last_Qsto + last_food * 1000.0
    dx0 = -p["kmax"] * x[0] + d
    if Dbar > 0:
        aa = 5.0 / (2.0 * Dbar * (1.0 - p["b"]))
        cc = 5.0 / (2.0 * Dbar * p["d"])
        kgut = p["kmin"] + (p["kmax"] - p["kmin"]) / 2.0 * (
            math.tanh(aa * (qsto - p["b"] * Dbar)) - math.tanh(cc * (qsto - p["d"] * Dbar)) + 2.0)
    else:
        kgut = p["kmax"]
    dx1 = p["kmax"] * x[0] - x[1] * kgut
    dx2 = kgut * x[1] - p["kabs"] * x[2]
    Rat = p["f"] * p["kabs"] * x[2] / p["BW"]
    EGPt = p["kp1"] - p["kp2"] * x[3] - p["kp3"] * x[8]
    Uiit = p["Fsnc"]
    Et = p["ke1"] * (x[3] - p["ke2"]) if x[3] > p["ke2"] else 0.0
    dx3 = max(EGPt, 0.0) + Rat - Uiit - Et - p["k1"] * x[3] + p["k2"] * x[4]
    dx3 = dx3 if x[3] >= 0 else 0.0
    Vmt = p["Vm0"] + p["Vmx"] * vmx_mult * x[6]
    Uidt = Vmt * x[4] / (p["Km0"] + x[4])
    dx4 = -Uidt + p["k1"] * x[3] - p["k2"] * x[4]
    dx4 = dx4 if x[4] >= 0 else 0.0
    dx5 = -(p["m2"] + p["m4"]) * x[5] + p["m1"] * x[9] + p["ka1"] * x[10] + p["ka2"] * x[11]
    It = x[5] / p["Vi"]
    dx5 = dx5 if x[5] >= 0 else 0.0
    dx6 = -p["p2u"] * x[6] + p["p2u"] * (It - p["Ib"])
    dx7 = -p["ki"] * (x[7] - It)
    dx8 = -p["ki"] * (x[8] - x[7])
    dx9 = -(p["m1"] + p["m30"]) * x[9] + p["m2"] * x[5]
    dx9 = dx9 if x[9] >= 0 else 0.0
    dx10 = insulin - (p["ka1"] + p["kd"]) * x[10]
    dx10 = dx10 if x[10] >= 0 else 0.0
    dx11 = p["kd"] * x[10] - p["ka2"] * x[11]
    dx11 = dx11 if x[11] >= 0 else 0.0
    dx12 = -p["ksc"] * x[12] + p["ksc"] * x[3]
    dx12 = dx12 if x[12] >= 0 else 0.0
    return [dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7, dx8, dx9, dx10, dx11, dx12]


class Patient:
    """Minute-by-minute patient, same meal-handling logic as simglucose."""

    def __init__(self, params: UVAParams):
        self.P = params
        self.x = list(params.x0)
        self.planned = 0.0
        self.last_cho = 0.0
        self.last_Qsto = self.x[0] + self.x[1]
        self.last_food = 0.0
        self.eating = False

    @property
    def glucose(self):
        return self.x[12] / self.P.p["Vg"]

    def step(self, cho_announce, insulin, vmx_mult=1.0, dt=1.0):
        self.planned += cho_announce
        if self.planned > 0:
            cho = min(EAT_RATE, self.planned)
            self.planned = max(0.0, self.planned - cho)
        else:
            cho = 0.0
        if cho > 0 and self.last_cho <= 0:
            self.last_Qsto = self.x[0] + self.x[1]
            self.last_food = 0.0
            self.eating = True
        if self.eating:
            self.last_food += cho
        if cho <= 0 and self.last_cho > 0:
            self.eating = False
        self.last_cho = cho
        p, x = self.P.p, self.x
        f = lambda s: _deriv(s, cho, insulin, p, self.last_Qsto, self.last_food, vmx_mult)
        k1 = f(x)
        k2 = f([a + dt / 2 * b for a, b in zip(x, k1)])
        k3 = f([a + dt / 2 * b for a, b in zip(x, k2)])
        k4 = f([a + dt * b for a, b in zip(x, k3)])
        self.x = [a + dt / 6 * (b + 2 * c + 2 * d + e) for a, b, c, d, e in zip(x, k1, k2, k3, k4)]
        self.x = [max(v, 0.0) if i in (3, 4, 5, 9, 10, 11, 12) else v for i, v in enumerate(self.x)]


# ---------------------------------------------------------------- scenarios

def meal_schedule(rng, n_days, scale):
    meals = []
    for d in range(n_days):
        base = d * 1440
        for hour, mu, sd in ((7.5, 45, 12), (12.5, 65, 18), (19.0, 70, 20)):
            t = base + int((hour + rng.normal(0, 0.6)) * 60)
            meals.append((t, float(np.clip(rng.normal(mu, sd), 10, 130)) * scale))
        if rng.random() < 0.45:
            meals.append((base + int((15.5 + rng.normal(0, 0.8)) * 60),
                          float(np.clip(rng.normal(20, 7), 5, 45)) * scale))
    return sorted(meals)


def exercise_profile(rng, T, n_days, per_day=1.5):
    """Multiplier on insulin-dependent glucose utilisation (Vmx)."""
    m = np.ones(T)
    for _ in range(int(rng.poisson(per_day * n_days))):
        start = int(rng.uniform(0, max(T - 120, 1)))
        dur = int(np.clip(rng.normal(45, 15), 20, 90))
        inten = float(np.clip(rng.normal(1.0, 0.3), 0.4, 1.8))
        end = min(start + dur, T)
        m[start:end] *= 1.0 + 1.2 * inten
        m[end:min(end + 180, T)] *= 1.0 + 0.4 * inten
    return m


def simulate_closed_loop(params: UVAParams, n_days, rng, controller, cgm_noise_sd=4.0,
                         missed_bolus_prob=0.10, bolus_error_sd=0.18, context_len=24,
                         exercise=False, exercise_per_day=1.5, decision_period=6,
                         extra_bolus=None):
    """Same contract as genai_dt.simulator.simulate_closed_loop."""
    T = n_days * 1440
    n_steps = T // CGM_PERIOD
    meal_arr = np.zeros(T); bolus_arr = np.zeros(T)
    for t, carbs in meal_schedule(rng, n_days, params.meal_scale):
        if t >= T:
            continue
        meal_arr[t] += carbs
        if rng.random() > missed_bolus_prob:
            dose = carbs / params.CR * float(np.clip(rng.normal(1.0, bolus_error_sd), 0.4, 1.6))
            bolus_arr[int(np.clip(t + rng.normal(5, 10), 0, T - 1))] += dose
    if extra_bolus is not None:
        for t, u in extra_bolus:
            bolus_arr[t] += u
    vmx = exercise_profile(rng, T, n_days, exercise_per_day) if exercise else np.ones(T)

    pat = Patient(params)
    cgm = np.zeros(n_steps, np.float32); truth = np.zeros(n_steps, np.float32)
    ins_step = np.zeros(n_steps, np.float32); carb_step = np.zeros(n_steps, np.float32)
    corr = np.zeros(n_steps, np.float32); abst = np.zeros(n_steps, bool)
    for s in range(n_steps):
        t0 = s * CGM_PERIOD
        extra = 0.0
        if controller is not None and s >= context_len and s % decision_period == 0:
            extra, ab = controller(cgm[:s], ins_step[:s], carb_step[:s], s)
            extra = float(np.clip(extra, 0.0, 8.0)); abst[s] = ab
        corr[s] = extra; bolus_arr[t0] += extra
        for k in range(CGM_PERIOD):
            t = t0 + k
            pat.step(meal_arr[t], params.basal_rate + bolus_arr[t], vmx[t])
        G = pat.glucose
        truth[s] = G
        cgm[s] = float(np.clip(G + rng.normal(0, cgm_noise_sd), 39, 400))
        ins_step[s] = bolus_arr[t0:t0 + CGM_PERIOD].sum()
        carb_step[s] = meal_arr[t0:t0 + CGM_PERIOD].sum()
    return dict(glucose=cgm, truth=truth, insulin=ins_step, carbs=carb_step,
                correction=corr, abstained=abst)


def measure_sensitivity(params: UVAParams, probe_min=200 * 5):
    """True 2-h glucose fall per unit, by running the same patient twice."""
    def run(extra):
        rng = np.random.default_rng(42)
        r = simulate_closed_loop(params, 1, rng, None, cgm_noise_sd=0.0, missed_bolus_prob=0.0,
                                 bolus_error_sd=0.0, extra_bolus=extra)
        return r["truth"]
    t_probe = 600            # 10:00, after breakfast has been absorbed
    a = run(None); b = run([(t_probe, 1.0)])
    s = t_probe // CGM_PERIOD + 24
    return max(float(a[s] - b[s]), 0.5)


def build_cohort(seed, patients_per_site=10, n_days=10):
    rng = np.random.default_rng(seed)
    cohort = []
    for name in PATIENTS:
        p = load_patient(name)
        if int(name.split("#")[1]) > patients_per_site:
            continue
        p.true_s_ins = measure_sensitivity(p)
        rec = simulate_closed_loop(p, n_days, rng, None)
        rec.update(site=p.site, params=p, pid=name)
        cohort.append(rec)
    return cohort


def validate(name="adult#001", minutes=1440):
    """Compare this integrator with simglucose's own on identical inputs."""
    from simglucose.patient.t1dpatient import T1DPatient, Action
    ref = T1DPatient.withName(name)
    mine = Patient(load_patient(name))
    basal = mine.P.basal_rate
    err = []
    for k in range(minutes):
        cho = 60.0 if k in (420, 720, 1140) else 0.0
        ins = basal + (5.0 if k in (425, 725, 1145) else 0.0)
        ref.step(Action(CHO=cho, insulin=ins))
        mine.step(cho, ins)
        err.append(abs(ref.observation.Gsub - mine.glucose))
    return float(np.max(err)), float(np.mean(err))
