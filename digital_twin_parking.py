"""
================================================================================
 DIGITAL TWIN — Χώρος Στάθμευσης (Parking) καταστήματος Lidl
================================================================================
Software-in-the-Loop προσομοίωση με ΔΥΟ σενάρια που τρέχουν παράλληλα, με την
ΙΔΙΑ ζήτηση πελατών, για δίκαιη σύγκριση:

    1. Προσομοίωση (χωρίς DT)  : κανένας έλεγχος, μόνο τα κανονικά ταμεία
    2. DT με πρόβλεψη          : εκτιμά την πληρότητα σε +H λεπτά και ανοίγει
                                 ταμεία νωρίτερα

Ίδια λογική και ίδιες παράμετροι με το parking_visual.html.

Τρέχει σε Google Colab ή τοπικά (numpy, και matplotlib για τα γραφήματα).

    python digital_twin_parking.py
    python digital_twin_parking.py --capacity 120 --horizon 45
    python digital_twin_parking.py --help        (όλες οι παράμετροι και τα όρια)

Αρχιτεκτονική:
    Demand --> ParkingSimulator --(κατάσταση)--> DigitalTwin
                      ^                               |
                      |------(μπάρα, ταμεία)----------|

Συγγραφή: εργασία Digital Twin
================================================================================
"""

import argparse
from dataclasses import dataclass

import numpy as np


# ==============================================================================
# 1. ΠΑΡΑΜΕΤΡΟΙ / ΔΙΑΜΟΡΦΩΣΗ
# ==============================================================================

@dataclass
class Config:
    # --- Χωρητικότητα parking ---
    capacity: int = 80                # συνολικές θέσεις στάθμευσης

    # --- Χρόνος προσομοίωσης (ξεκινά Δευτέρα, στο άνοιγμα) ---
    minutes_per_day: int = 24 * 60
    days: int = 7
    open_hour: int = 8                # ώρα ανοίγματος Lidl
    close_hour: int = 21              # ώρα κλεισίματος Lidl

    # --- Ρυθμοί (ανά λεπτό) ---
    base_arrival_rate: float = 0.9    # μέσες αφίξεις/λεπτό σε κανονικές ώρες
    peak_arrival_rate: float = 2.4    # μέσες αφίξεις/λεπτό σε ώρες αιχμής
    mu_per_register: float = 0.45     # αποχωρήσεις/λεπτό ανά ανοιχτό ταμείο

    # --- Χρόνος ψωνίσματος ανά πελάτη (λεπτά) ---
    shop_min: int = 8
    shop_max: int = 38

    # --- Ταμεία ---
    registers_normal: int = 2
    registers_alert: int = 3
    registers_max: int = 5

    # --- Κατώφλια αποφάσεων (Digital Twin) ---
    threshold_alert: float = 0.75
    threshold_critical: float = 0.90
    hysteresis: float = 0.05          # για να μην "τρεμοπαίζουν" οι αποφάσεις

    # --- Πρόβλεψη ---
    horizon: int = 30                 # πόσα λεπτά μπροστά κοιτά το DT

    # --- Ώρες αιχμής ---
    peak_centers: tuple = (11.0, 13.0, 19.0)
    peak_width: float = 1.1

    # --- Εβδομαδιαίο χρονοδιάγραμμα (Δευτ=0 ... Κυρ=6) ---
    day_names: tuple = ("Δευ", "Τρι", "Τετ", "Πεμ", "Παρ", "Σαβ", "Κυρ")
    day_intensity: tuple = (0.80, 0.80, 0.85, 0.95, 1.15, 1.35, 0.0)
    closed_days: tuple = (6,)         # Κυριακή κλειστά

    seed: int = 42


# (id, όνομα, χρώμα)
SCENARIOS = (
    ("sim", "Προσομοίωση (χωρίς DT)", "#8f8c85"),
    ("pred", "DT με πρόβλεψη", "#d95700"),
)

MODES = ("NORMAL", "ALERT", "CRITICAL")


# ==============================================================================
# 2. ΖΗΤΗΣΗ  (κοινή για όλα τα σενάρια)
# ==============================================================================

def day_of(cfg: Config, minute: int) -> int:
    return (minute // cfg.minutes_per_day) % 7


def arrival_rate(cfg: Config, minute: int) -> float:
    """Ρυθμός αφίξεων λ(t) με βάση την ώρα ΚΑΙ την ημέρα της εβδομάδας."""
    day = day_of(cfg, minute)
    hour = (minute % cfg.minutes_per_day) / 60.0

    if day in cfg.closed_days:
        return 0.0
    if hour < cfg.open_hour or hour >= cfg.close_hour:
        return 0.0

    rate = cfg.base_arrival_rate
    for c in cfg.peak_centers:
        bump = (cfg.peak_arrival_rate - cfg.base_arrival_rate) \
               * np.exp(-((hour - c) ** 2) / (2 * cfg.peak_width ** 2))
        rate = max(rate, cfg.base_arrival_rate + bump)
    return float(rate * cfg.day_intensity[day])


# ==============================================================================
# 3. ΠΡΟΣΟΜΟΙΩΤΗΣ  (Virtual Physical Twin — ο "εικονικός φυσικός κόσμος")
# ==============================================================================

class ParkingSimulator:
    """
    Κρατά τα αυτοκίνητα που είναι μέσα. Κάθε αυτοκίνητο είναι ο χρόνος
    ψωνίσματος που του απομένει (<= 0 σημαίνει "έτοιμο να φύγει").
    """

    def __init__(self, cfg: Config, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.cars = []

    @property
    def occupancy(self) -> int:
        return len(self.cars)

    def step(self, barrier_open: bool, n_registers: int, shop_times) -> int:
        """
        Ένα λεπτό προσομοίωσης.
        shop_times : ένας χρόνος ψωνίσματος για κάθε πελάτη που θέλει να μπει
        Επιστρέφει τους χαμένους πελάτες (κλειστή μπάρα ή γεμάτο parking).
        """
        cfg = self.cfg

        # --- Αφίξεις ---
        free = cfg.capacity - self.occupancy
        accepted = min(len(shop_times), free) if barrier_open else 0
        self.cars.extend(shop_times[:accepted])

        # --- Αποχωρήσεις: μόνο όσοι τελείωσαν, με όριο τα ανοιχτά ταμεία ---
        served = self.rng.poisson(n_registers * cfg.mu_per_register)
        remaining = []
        for t in self.cars:
            if t <= 0 and served > 0:
                served -= 1
            else:
                remaining.append(t - 1)   # περνάει ένα λεπτό
        self.cars = remaining

        return len(shop_times) - accepted


# ==============================================================================
# 4. DIGITAL TWIN  (κλειστός βρόχος — εκτίμηση, πρόβλεψη, αποφάσεις)
# ==============================================================================

@dataclass
class ControlDecision:
    barrier_open: bool
    n_registers: int
    mode: str               # "NORMAL", "ALERT", "CRITICAL", "OPEN-LOOP"
    by_forecast: bool = False


class DigitalTwin:
    """
    Ανοίγει ταμεία με βάση την τρέχουσα ΚΑΙ την προβλεπόμενη πληρότητα.
    Η μπάρα κλείνει ΜΟΝΟ με την πραγματική πληρότητα.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mode = "NORMAL"            # από την πραγματική πληρότητα
        self.forecast_mode = "NORMAL"   # από την πρόβλεψη
        self.effective = "NORMAL"
        self.events = []                # (minute, old_mode, new_mode)

    def _step_mode(self, mode: str, fill: float) -> str:
        """Λογική κατωφλίων με υστέρηση."""
        cfg = self.cfg
        if mode == "NORMAL":
            if fill >= cfg.threshold_critical:
                return "CRITICAL"
            if fill >= cfg.threshold_alert:
                return "ALERT"
        elif mode == "ALERT":
            if fill >= cfg.threshold_critical:
                return "CRITICAL"
            if fill < cfg.threshold_alert - cfg.hysteresis:
                return "NORMAL"
        elif mode == "CRITICAL":
            if fill < cfg.threshold_critical - cfg.hysteresis:
                return "ALERT"
        return mode

    def forecast(self, cars, minute: int) -> float:
        """
        Πληρότητα σε +horizon λεπτά = τώρα + αναμενόμενες αφίξεις (εβδομαδιαίο
        προφίλ) − αποχωρήσεις (όσοι τελειώνουν το ψώνισμα, με όριο τη
        δυναμικότητα των ταμείων στην κανονική λειτουργία).
        """
        cfg = self.cfg
        arrivals = sum(arrival_rate(cfg, minute + k) for k in range(cfg.horizon))
        finishing = sum(1 for t in cars if t <= cfg.horizon)
        departures = min(finishing,
                         cfg.registers_normal * cfg.mu_per_register * cfg.horizon)
        return max(0.0, len(cars) + arrivals - departures)

    def decide(self, cars, minute: int) -> ControlDecision:
        cfg = self.cfg
        self.mode = self._step_mode(self.mode, len(cars) / cfg.capacity)
        level = MODES.index(self.mode)
        by_forecast = False

        predicted = self.forecast(cars, minute) / cfg.capacity
        self.forecast_mode = self._step_mode(self.forecast_mode, predicted)
        if MODES.index(self.forecast_mode) > level:
            level = MODES.index(self.forecast_mode)
            by_forecast = True

        if MODES[level] != self.effective:
            self.events.append((minute, self.effective, MODES[level]))
            self.effective = MODES[level]

        registers = (cfg.registers_normal, cfg.registers_alert,
                     cfg.registers_max)[level]
        return ControlDecision(self.mode != "CRITICAL", registers,
                               MODES[level], by_forecast)


# ==============================================================================
# 5. ΒΡΟΧΟΣ ΠΡΟΣΟΜΟΙΩΣΗΣ  (Software-in-the-Loop)
# ==============================================================================

def run(cfg: Config):
    """
    Τρέχει cfg.days ημέρες, ξεκινώντας Δευτέρα στο άνοιγμα, και τα δύο
    σενάρια μαζί. Επιστρέφει dict: id σεναρίου -> αποτελέσματα.
    """
    seeds = np.random.SeedSequence(cfg.seed).spawn(1 + len(SCENARIOS))
    demand_rng = np.random.default_rng(seeds[0])

    T = cfg.days * cfg.minutes_per_day
    start = cfg.open_hour * 60
    lam = np.zeros(T)

    sims, twins, res = {}, {}, {}
    for (sid, _, _), seed in zip(SCENARIOS, seeds[1:]):
        sims[sid] = ParkingSimulator(cfg, np.random.default_rng(seed))
        twins[sid] = None if sid == "sim" else DigitalTwin(cfg)
        res[sid] = {
            "occupancy": np.zeros(T),
            "registers": np.zeros(T),
            "lost": np.zeros(T),
            "barrier_closed": np.zeros(T, dtype=bool),
        }

    for i in range(T):
        minute = start + i
        lam[i] = arrival_rate(cfg, minute)
        # Κοινή ζήτηση αυτού του λεπτού για όλα τα σενάρια
        demand = demand_rng.poisson(lam[i])
        shop_times = demand_rng.uniform(cfg.shop_min, cfg.shop_max, demand).tolist()

        for sid, _, _ in SCENARIOS:
            sim, twin = sims[sid], twins[sid]
            if twin is None:
                d = ControlDecision(True, cfg.registers_normal, "OPEN-LOOP")
            else:
                d = twin.decide(sim.cars, minute)
            lost = sim.step(d.barrier_open, d.n_registers, shop_times)

            r = res[sid]
            r["occupancy"][i] = sim.occupancy
            r["registers"][i] = d.n_registers
            r["lost"][i] = lost
            r["barrier_closed"][i] = not d.barrier_open

    for sid, _, _ in SCENARIOS:
        res[sid]["events"] = twins[sid].events if twins[sid] else []

    return {"scenarios": res, "lam": lam, "start": start, "cfg": cfg}


# ==============================================================================
# 6. ΑΝΑΦΟΡΑ
# ==============================================================================

def print_summary(out):
    cfg = out["cfg"]
    res = out["scenarios"]
    open_mask = out["lam"] > 0       # μετράμε μόνο τις ώρες λειτουργίας
    base_lost = res["sim"]["lost"].sum()

    print("=" * 100)
    print(f" DIGITAL TWIN — Parking Lidl : {cfg.days} ημέρες, "
          f"{cfg.capacity} θέσεις, πρόβλεψη +{cfg.horizon}'")
    print("=" * 100)
    print(f"{'Σενάριο':<26}{'Χαμένοι':>9}{'vs χωρίς DT':>13}{'Μπάρα κλ.(λ)':>14}"
          f"{'Γεμάτο(λ)':>11}{'Μέγ.πληρ.':>11}{'Μέσα ταμεία':>13}")
    for sid, name, _ in SCENARIOS:
        r = res[sid]
        lost = r["lost"].sum()
        change = "—" if sid == "sim" or base_lost == 0 \
            else f"{100 * (lost - base_lost) / base_lost:+.0f}%"
        closed = int(r["barrier_closed"][open_mask].sum())
        full = int((r["occupancy"][open_mask] >= cfg.capacity).sum())
        peak = 100 * r["occupancy"].max() / cfg.capacity
        regs = r["registers"][open_mask].mean() if open_mask.any() else 0.0
        print(f"{name:<26}{int(lost):>9}{change:>13}{closed:>14}{full:>11}"
              f"{peak:>10.0f}%{regs:>13.2f}")

    print("\n[Χαμένοι πελάτες ανά ημέρα]")
    print(f"{'Ημέρα':<8}" + "".join(f"{name:>26}" for _, name, _ in SCENARIOS))
    day_idx = ((out["start"] + np.arange(len(out["lam"]))) // cfg.minutes_per_day)
    for d in np.unique(day_idx[open_mask]):
        sel = day_idx == d
        print(f"{cfg.day_names[d % 7]:<8}" + "".join(
            f"{int(res[sid]['lost'][sel].sum()):>26}" for sid, _, _ in SCENARIOS))

    events = res["pred"]["events"]
    print(f"\n[Αλλαγές κατάστασης «DT με πρόβλεψη»: {len(events)} συνολικά]")
    mpd = cfg.minutes_per_day
    for minute, old, new in events[:15]:
        day = cfg.day_names[(minute // mpd) % 7]
        hh, mm = divmod(minute % mpd, 60)
        print(f"  {day} {hh:02d}:{mm:02d}  {old:>8s} -> {new}")
    if len(events) > 15:
        print(f"  ... (+{len(events) - 15} ακόμη)")


# ==============================================================================
# 7. ΟΠΤΙΚΟΠΟΙΗΣΗ
# ==============================================================================

def plot_results(out, filename="parking_digital_twin_week.png"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nΔεν βρέθηκε το matplotlib, οπότε δεν σχεδιάζονται γραφήματα.")
        print("Εγκατάσταση:  pip install matplotlib")
        return

    cfg = out["cfg"]
    res = out["scenarios"]
    T = len(out["lam"])
    days_axis = (out["start"] + np.arange(T)) / cfg.minutes_per_day
    cap = cfg.capacity

    fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)

    for sid, name, color in SCENARIOS:
        r = res[sid]
        axes[0].plot(days_axis, r["occupancy"], color=color, lw=1, label=name)
        axes[1].step(days_axis, r["registers"], where="post", color=color,
                     lw=1, alpha=0.8, label=name)
        axes[2].plot(days_axis, np.cumsum(r["lost"]), color=color, lw=1.6,
                     label=name)
    axes[3].plot(days_axis, out["lam"], color="#55585c", lw=0.9,
                 label="λ(t) — ρυθμός αφίξεων")

    axes[0].axhline(cap, color="k", ls="--", lw=1, label=f"Χωρητικότητα ({cap})")
    axes[0].axhline(cfg.threshold_alert * cap, color="#a87b00", ls=":",
                    label=f"{cfg.threshold_alert:.0%} (Alert)")
    axes[0].axhline(cfg.threshold_critical * cap, color="#c8102e", ls=":",
                    label=f"{cfg.threshold_critical:.0%} (Critical)")

    titles = ("Πληρότητα parking", "Ανοιχτά ταμεία",
              "Χαμένοι πελάτες (αθροιστικά)", "Προφίλ ζήτησης")
    ylabels = ("Αυτοκίνητα", "Ταμεία", "Πελάτες", "Αφίξεις / λεπτό")
    for ax, title, ylabel in zip(axes, titles, ylabels):
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper left", fontsize=8, ncol=2)
        ax.grid(alpha=0.3)
        for d in range(cfg.days + 1):
            ax.axvline(d, color="gray", lw=0.8, alpha=0.4)

    axes[-1].set_xlabel("Ημέρα εβδομάδας")
    ticks = np.arange(cfg.days)
    axes[-1].set_xticks(ticks + 0.5)
    axes[-1].set_xticklabels([cfg.day_names[d % 7] for d in ticks])
    axes[-1].set_xlim(0, cfg.days + cfg.open_hour / 24)

    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    print(f"\nΤο γράφημα αποθηκεύτηκε ως '{filename}'")
    plt.show()


# ==============================================================================
# 8. ΕΚΤΕΛΕΣΗ  (οι παράμετροι αντιστοιχούν στα sliders του HTML)
# ==============================================================================

def ranged(kind, low, high):
    def parse(text):
        value = kind(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"επιτρεπτό εύρος: {low} έως {high}")
        return value
    return parse


# (όρισμα, πεδίο Config, τύπος, ελάχιστο, μέγιστο, περιγραφή)
PARAMS = (
    ("capacity", "capacity", int, 40, 150, "θέσεις στάθμευσης"),
    ("base-rate", "base_arrival_rate", float, 0.3, 2, "βασικός ρυθμός αφίξεων"),
    ("peak-rate", "peak_arrival_rate", float, 1, 5, "ρυθμός αιχμής"),
    ("reg-normal", "registers_normal", int, 1, 5, "ταμεία κανονικά"),
    ("reg-alert", "registers_alert", int, 2, 7, "ταμεία σε ALERT"),
    ("reg-max", "registers_max", int, 3, 10, "ταμεία σε CRITICAL"),
    ("mu", "mu_per_register", float, 0.2, 1, "εξυπηρέτηση ανά ταμείο"),
    ("alert", "threshold_alert", int, 50, 85, "κατώφλι ALERT (%%)"),
    ("critical", "threshold_critical", int, 80, 98, "κατώφλι CRITICAL (%%)"),
    ("hysteresis", "hysteresis", int, 1, 15, "υστέρηση (%%)"),
    ("shop-min", "shop_min", int, 3, 20, "ελάχιστος χρόνος ψωνίσματος"),
    ("shop-max", "shop_max", int, 20, 60, "μέγιστος χρόνος ψωνίσματος"),
    ("horizon", "horizon", int, 10, 60, "ορίζοντας πρόβλεψης (λεπτά)"),
    ("days", "days", int, 1, 28, "ημέρες προσομοίωσης"),
    ("seed", "seed", int, 0, 999999, "σπόρος τυχαιότητας"),
)
PERCENT = {"threshold_alert", "threshold_critical", "hysteresis"}


def config_from_args(argv=None) -> tuple:
    parser = argparse.ArgumentParser(description="Digital Twin — Parking Lidl")
    for flag, field, kind, low, high, text in PARAMS:
        default = getattr(Config, field)
        if field in PERCENT:
            default = round(default * 100)
        parser.add_argument(f"--{flag}", dest=field, type=ranged(kind, low, high),
                            default=default,
                            help=f"{text} [{low}-{high}, προεπιλογή {default}]")
    parser.add_argument("--no-plot", action="store_true", help="χωρίς γραφήματα")
    # parse_known_args: ώστε να μη "σκάει" στα εσωτερικά ορίσματα του Colab
    args, unknown = parser.parse_known_args(argv)
    if any(u.startswith("--") for u in unknown):
        parser.error(f"άγνωστα ορίσματα: {' '.join(unknown)}")

    values = vars(args)
    no_plot = values.pop("no_plot")
    for field in PERCENT:
        values[field] /= 100
    cfg = Config(**values)

    # Συνέπεια τιμών, όπως στο HTML
    cfg.peak_arrival_rate = max(cfg.peak_arrival_rate, cfg.base_arrival_rate)
    cfg.shop_max = max(cfg.shop_max, cfg.shop_min)
    cfg.threshold_alert = min(cfg.threshold_alert, cfg.threshold_critical - 0.02)
    return cfg, no_plot


if __name__ == "__main__":
    cfg, no_plot = config_from_args()
    out = run(cfg)
    print_summary(out)
    if not no_plot:
        plot_results(out)
