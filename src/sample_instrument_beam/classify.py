"""Rules that turn the evidence of ``features.py`` into an origin, a reason and a confidence.

The order follows a microscopist's checklist: detector first (cheap and unambiguous), then the stage log, then
dose-driven damage where the material and the dose make it physically possible, then optical or structural steps.
Anything left is the specimen simply following the stage.

Every rule compares one *evidence* value (larger = stronger) with a threshold. The decision records the rule that
fired and its margin ``log(evidence / threshold)``, so a decision close to its threshold is reported as uncertain
rather than hidden. Thresholds come in two kinds:

* fixed by physics or statistics (stage readout error, knock-on threshold, critical exposure, z-scores);
* placed in the gap between dev classes (``LEARNED``). ``fit_thresholds`` re-derives those from any labelled
  subset, which is how the leave-one-out estimate in ``scripts/validate.py`` is made.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable

# --- physics and instrument constants (not fitted to labels) ------------------------------------------------------
STAGE_READOUT_NM = 0.02
GRAPHENE_KNOCK_ON_KV = 86.0  # C displacement threshold in graphene (~86 keV; Meyer et al. 2012)
BIO_CRITICAL_DOSE = 14.0  # e/A^2: Grant & Grigorieff (2015) critical exposure at ~10 A, 0.245*10**1.665 + 2.81
NEVER_BEAM = {"au", "si", "sto"}  # README: Au, Si and SrTiO3 never show beam damage
ALWAYS_BEAM = {"mof"}  # README: UiO-66 only occurs as beam
STEP_MIN_MARGIN = 0.4  # calibration guard: weak step needs a second independent drift cue

FIXED = {
    "saturated_persistent": 3.0,  # exact full-scale pixels at the same detector coordinates in multiple frames
    "saturated_fixed_ratio": 0.5,  # repeated pixels must account for at least half of the saturated pixels
    "hot_persistent": 3.0,  # hot pixels at one detector position in >= 2 frames ...
    "hot_consistency": 0.5,  # ... making up at least half of the hot pixels of a typical affected frame
    "column_persistent_z": 12.0,  # column-mean residual z in two frames
    "column_last_z": 20.0,  # a column that appears only in the last frame cannot persist: demand more
    "drift_step_nm": 7 * STAGE_READOUT_NM,  # jump between neighbours, ~5 sigma of a difference of two readouts
    "drift_velocity_nm": 0.08,  # nm/frame, above the slow creep seen in every class (<= 0.03)
    "drift_misfit_nm": 0.05,  # the ten pairwise registrations must agree this well
}


# --- evidence values of the image rules (larger = stronger) -------------------------------------------------------
def _ratio(a: float, b: float) -> float:
    return a / max(b, 1e-3)


EVIDENCE: dict[str, Callable[[dict], float]] = {
    "thon_step": lambda x: x["thon_nb_worst"],
    "sim_step": lambda x: 1.0 - x["sim_nb_worst"],
    "sim_ratio_step": lambda x: 1.0 - _ratio(x["sim_nb_worst"], x["sim_nb_others"]),
    "bragg_step": lambda x: abs(x["bragg_jump"]),
    "env_step": lambda x: abs(x["env_jump"]),
    "thon_ratio": lambda x: _ratio(x["thon_nb_worst"], x["thon_nb_others"]),
    "gr_env_damage": lambda x: -x["env_total"],
    "gr_fade_damage": lambda x: x["fade_last"] - 1.0,
    "progressive": lambda x: x["sim_progressive"],
    "crystal_loss": lambda x: -x["bragg_total"],
    "bio_fade": lambda x: 1.0 - x["fade_last"],
}

RULE_KIND = {
    "thon_step": "focus/astigmatism step",
    "sim_step": "structural step",
    "sim_ratio_step": "structural step",
    "bragg_step": "lattice-contrast step",
    "env_step": "focus (envelope) step",
    "thon_ratio": "Thon-ring step",
}

RULE_TEXT = {
    "thon_step": "Thon-ring (focus/astigmatism) step",
    "sim_step": "image changed between neighbours",
    "sim_ratio_step": "image changed between neighbours",
    "bragg_step": "lattice-contrast step",
    "env_step": "envelope (focus) step",
    "thon_ratio": "Thon-ring step",
}

# instrument step rules per specimen family: (rule, threshold key)
STEP_RULES = {
    "au": [("thon_step", "thon_step@ausi"), ("sim_step", "sim_step@ausi")],
    "si": [("thon_step", "thon_step@ausi"), ("sim_step", "sim_step@ausi")],
    "sto": [("bragg_step", "bragg_step@sto"), ("sim_step", "sim_step@sto")],
    "gr": [("sim_ratio_step", "sim_ratio_step@gr"), ("bragg_step", "bragg_step@gr")],
    "bio": [("env_step", "env_step@bio"), ("bragg_step", "bragg_step@bio"), ("thon_ratio", "thon_ratio@bio")],
}

# thresholds placed between the dev classes (hand-set defaults; ``fit_thresholds`` reproduces them from data)
LEARNED = {
    "thon_step@ausi": 2.0,
    "sim_step@ausi": 0.20,  # neighbour similarity below 0.80
    "bragg_step@sto": 0.20,
    "sim_step@sto": 0.50,  # SrTiO3 lattice images are more sensitive to sub-pixel errors
    "sim_ratio_step@gr": 0.40,  # worst neighbour similarity below 60 % of the others
    "bragg_step@gr": 0.25,
    "env_step@bio": 0.50,
    "bragg_step@bio": 0.50,
    "thon_ratio@bio": 2.0,
    "gr_env_damage": 1.5,  # cumulative high-frequency loss
    "gr_fade_damage": 0.10,  # low-pass contrast growth (holes, amorphous patches)
    "progressive": 1.12,  # frames far apart differ more than neighbours do (change keeps going)
    "crystal_loss": 0.15,  # loss of Bragg (lattice) power over the series
    "bio_fade": 0.15,  # loss of low-pass contrast of soft matter (mass loss)
}

DEFAULT_THRESHOLDS = {**FIXED, **LEARNED}


@dataclass
class Decision:
    origin: str
    reason: str
    margin: float  # log(evidence / threshold) of the deciding rule (larger = clearer)
    onset: int = -1
    kind: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def confidence(self) -> str:
        if self.margin >= 0.5:
            return "high"
        if self.margin >= 0.15:
            return "medium"
        return "low"


def _m(value: float, threshold: float) -> float:
    """log(value/threshold); positive when the rule fires."""
    return math.log(max(value, 1e-9) / max(threshold, 1e-9))


def detector_or_drift(x: dict, t: dict, misses: list | None = None) -> Decision | None:
    """Rules 1-2, which need no knowledge of the specimen."""
    # 1. detector: defects fixed in the detector frame
    m_saturated = min(
        _m(x.get("saturated_persistent", 0), t["saturated_persistent"]),
        _m(x.get("saturated_fixed_ratio", 0), t["saturated_fixed_ratio"]),
    )
    if m_saturated >= 0:
        return Decision(
            "instrument",
            "repeated full-scale pixel clipping fixed on the detector",
            m_saturated,
            onset=int(x.get("saturated_onset", -1)),
            kind="saturated detector pixels",
        )

    m_hot = min(_m(x["hot_persistent"] + 1e-3, t["hot_persistent"]), _m(x["hot_consistency"] + 1e-3,
                                                                          t["hot_consistency"]))
    m_det = max(m_hot, _m(x["col_persistent"], t["column_persistent_z"]), _m(x["col_z_last"], t["column_last_z"]))
    if m_det >= 0:
        return Decision("instrument", "detector defect fixed on the detector (hot pixels / gain column)", m_det,
                        onset=int(x["defect_onset"]), kind="detector defect")
    # 2. stage: unlogged motion, only when the pairwise registrations agree with each other
    m_drift = max(_m(x["drift_step_max_nm"], t["drift_step_nm"]), _m(x["drift_velocity_nm"], t["drift_velocity_nm"]))
    consistent = x["drift_misfit_nm"] < t["drift_misfit_nm"]
    if m_drift >= 0 and consistent:
        kind = "drift (jump)" if x["drift_moving_steps"] == 1 else "drift (steady)"
        return Decision("instrument", "specimen moved without a logged stage move", m_drift,
                        onset=int(x["drift_onset"]), kind=kind)
    if consistent and misses is not None:
        misses.append((m_drift, "drift"))
    return None


def image_beam_evidence(x: dict, t: dict) -> float:
    """Margin of the dose-independent beam test: the change keeps accumulating *and* looks like damage.

    Damage signature by material: graphene loses atomic-resolution contrast while holes raise low-pass contrast;
    soft matter loses low-pass contrast (mass loss); crystals lose Bragg power.
    """
    progressive = _m(EVIDENCE["progressive"](x), t["progressive"])
    if x["specimen"] == "gr":
        signature = min(_m(EVIDENCE["gr_env_damage"](x), t["gr_env_damage"]),
                        _m(EVIDENCE["gr_fade_damage"](x), t["gr_fade_damage"]))
    elif x["specimen"] == "bio":
        signature = _m(EVIDENCE["bio_fade"](x), t["bio_fade"])
    else:
        signature = _m(EVIDENCE["crystal_loss"](x), t["crystal_loss"])
    return min(progressive, signature)


def classify(x: dict, t: dict | None = None, use_material_prior: bool = True, use_dose_prior: bool = True,
             step_min_margin: float = STEP_MIN_MARGIN, weak_step_drift_corroboration: bool = True) -> Decision:
    """Classify one case from its feature dictionary.

    ``use_material_prior`` toggles the README's material facts (MOF always beam; Au/Si/SrTiO3 never beam).
    ``use_dose_prior`` toggles the physics priors on dose (bio critical exposure, graphene knock-on threshold);
    without them beam must be shown by image evidence alone.
    """
    t = DEFAULT_THRESHOLDS if t is None else t
    sp = x["specimen"]
    misses: list[tuple[float, str]] = []

    # 1-2. detector defect or unlogged stage motion
    first = detector_or_drift(x, t, misses)
    if first is not None:
        return first

    # 3. beam damage, where material and dose allow it
    img = image_beam_evidence(x, t)  # dose-independent image evidence of progressive damage
    img_note = (f"image: change keeps accumulating (progressive index {x['sim_progressive']:.2f}) with a damage "
                f"signature" if img >= 0 else f"image: no clear progressive damage (margin {img:+.2f})")
    if sp in ALWAYS_BEAM and use_material_prior:
        return Decision("beam", "radiation-sensitive MOF (material prior)", max(img, 0.3) if img >= 0 else 0.1,
                        onset=int(x.get("damage_onset", -1)), kind="radiolysis",
                        notes=[img_note])
    beam_possible = not (use_material_prior and sp in NEVER_BEAM)
    if beam_possible and use_dose_prior and sp == "gr":
        if x["kV"] >= GRAPHENE_KNOCK_ON_KV and img >= 0:
            return Decision("beam", f"progressive lattice damage at {x['kV']:.0f} kV (above the knock-on threshold)",
                            img, onset=int(x.get("damage_onset", -1)), kind="knock-on damage", notes=[img_note])
        misses.append((img if x["kV"] >= GRAPHENE_KNOCK_ON_KV else -1.0, "knock-on damage"))
    elif beam_possible and use_dose_prior and sp == "bio":
        dose = _m(x["total_dose"], BIO_CRITICAL_DOSE)
        if dose >= 0:
            # two independent lines of evidence: concordant -> the stronger one counts; discordant -> low
            return Decision("beam", "accumulated dose above the critical exposure (radiolysis)",
                            max(dose, img) if img >= 0 else min(dose, 0.1), onset=int(x.get("damage_onset", -1)),
                            kind="radiolysis", notes=[img_note])
        misses.append((dose, "critical dose"))
    elif beam_possible:
        if img >= 0:
            return Decision("beam", "change keeps accumulating with dose (image evidence only)", img,
                            onset=int(x.get("damage_onset", -1)), kind="beam damage", notes=[img_note])
        misses.append((img, "progressive damage"))

    # 4. optics or structure changed in one step
    step = []
    for rule, key in STEP_RULES.get(sp, []):
        at = {"thon_step": "thon_nb_worst_at", "sim_step": "sim_nb_worst_at", "sim_ratio_step": "sim_nb_worst_at",
              "bragg_step": "bragg_jump_at", "env_step": "env_jump_at", "thon_ratio": "thon_nb_worst_at"}[rule]
        step.append((_m(EVIDENCE[rule](x), t[key]), rule, int(x[at])))
    if step:
        margin, rule, at = max(step, key=lambda s: s[0])
        drift_support = _m(x["drift_step_max_nm"], t["drift_step_nm"])
        if margin >= 0 and (margin >= step_min_margin or (weak_step_drift_corroboration and drift_support >= 0)):
            # A barely-over-threshold image statistic alone is fragile on a 30-case dev set. Keep a weak
            # one-step decision only when a separate registration measurement also indicates a large
            # unlogged displacement. The standard drift rule above still requires consistent pairwise fits.
            notes = ["weak step corroborated by large unlogged displacement"] if margin < step_min_margin else []
            return Decision("instrument", RULE_TEXT[rule], margin, onset=at, kind=RULE_KIND[rule], notes=notes)
        misses.extend((m, RULE_TEXT[r]) for m, r, _ in step)

    # 5. nothing but the specimen following the stage
    if misses:
        nearest = max(misses, key=lambda c: c[0])
        return Decision("sample", "everything follows the stage log", -nearest[0], kind="none",
                        notes=[f"closest alternative: {nearest[1]}"])
    return Decision("sample", "everything follows the stage log", 1.0, kind="none")


# --- fitting the learned thresholds ---------------------------------------------------------------------------------
def _gap_threshold(pos: list[float], neg: list[float], default: float) -> float:
    """Threshold for 'evidence above threshold' rules: geometric middle of the gap above the negatives.

    Only positives above every negative count (in an OR-group, a positive caught by another rule may be weak on
    this one). Without such a positive the default is kept; without negatives, half the weakest positive is used.
    """
    neg = [v for v in neg if v > 0]
    top_neg = max(neg) if neg else None
    sep = [v for v in pos if top_neg is None or v > top_neg]
    if top_neg is None:
        return 0.5 * min(sep) if sep else default
    if not sep:
        return default
    return math.sqrt(top_neg * min(sep))


def fit_thresholds(records: Iterable[dict], base: dict | None = None) -> dict:
    """Re-derive every ``LEARNED`` threshold from labelled records (dicts with ``label``)."""
    t = dict(DEFAULT_THRESHOLDS if base is None else base)
    recs = [r for r in records if r.get("label") and detector_or_drift(r, t) is None]

    def split(rule: str, specimens: set, positive: str, extra=lambda r: True):
        sub = [r for r in recs if r["specimen"] in specimens and extra(r)]
        pos = [EVIDENCE[rule](r) for r in sub if r["label"] == positive]
        neg = [EVIDENCE[rule](r) for r in sub if r["label"] != positive]
        return pos, neg

    not_beam = lambda r: r["label"] != "beam"
    bio_low = lambda r: r["total_dose"] < BIO_CRITICAL_DOSE
    for key, (rule, spec, positive, extra) in {
        "thon_step@ausi": ("thon_step", {"au", "si"}, "instrument", not_beam),
        "sim_step@ausi": ("sim_step", {"au", "si"}, "instrument", not_beam),
        "bragg_step@sto": ("bragg_step", {"sto"}, "instrument", not_beam),
        "sim_step@sto": ("sim_step", {"sto"}, "instrument", not_beam),
        "sim_ratio_step@gr": ("sim_ratio_step", {"gr"}, "instrument", not_beam),
        "bragg_step@gr": ("bragg_step", {"gr"}, "instrument", not_beam),
        "env_step@bio": ("env_step", {"bio"}, "instrument", bio_low),
        "bragg_step@bio": ("bragg_step", {"bio"}, "instrument", bio_low),
        "thon_ratio@bio": ("thon_ratio", {"bio"}, "instrument", bio_low),
        "gr_env_damage": ("gr_env_damage", {"gr"}, "beam", lambda r: True),
        "gr_fade_damage": ("gr_fade_damage", {"gr"}, "beam", lambda r: True),
        "progressive": ("progressive", {"gr", "bio", "mof", "au", "si", "sto"}, "beam", lambda r: True),
        "crystal_loss": ("crystal_loss", {"mof", "au", "si", "sto"}, "beam", lambda r: True),
        "bio_fade": ("bio_fade", {"bio"}, "beam", lambda r: True),
    }.items():
        pos, neg = split(rule, spec, positive, extra)
        t[key] = _gap_threshold(pos, neg, LEARNED[key])
    return t
