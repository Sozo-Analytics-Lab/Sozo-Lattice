"""Bridge from Sozo Lattice to a SozoGraph passport: per-person repair competence and adapted guidance.

SozoGraph 0.4 scores agents with a Beta posterior per (agent, domain) and ages claims with Weibull
survival. The bridge applies the same maths to a person's repair skills:

- Each skill domain (bonding, solvent_welding, heat_welding, fastening, sewing, soldering) holds a Beta
  posterior from dated repair outcomes the person reported (held = success, failed = failure), starting
  from a weak prior of KAPPA pseudo-observations at PRIOR_Q.
- Each outcome is weighted by its own Weibull survival since it happened, so stale skill drifts back
  toward the prior and a new outcome adds weight for itself only.
- Methods are ranked by P_phys(material, method) x the 10th percentile of competence. Both are priors in
  v1.2: P_phys is a published rule table and competence has never been fitted to real outcomes. The score
  is an ordering, not a success rate, and every recommendation says so.

Passport shape (a section of a SozoGraph passport, stored as claims of kind "skill"):
  {"skills": {"repair.bonding": {"events": [{"held": true, "date": "2026-11-02"}, ...]}, ...}}
Older aggregate records {"held": 3, "failed": 1, "last_practised": "..."} are read as dated at last_practised.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

KAPPA = 4.0                # prior strength in pseudo-observations, as in SozoGraph trust.py
PRIOR_Q = 0.5              # a first-timer is a coin flip until outcomes say otherwise
SKILL_SCALE_DAYS = 365.0   # Weibull scale for an unpractised repair skill
SKILL_SHAPE = 1.0

DOMAINS = ("bonding", "solvent_welding", "heat_welding", "fastening", "sewing", "soldering")
METHOD_DOMAIN = {"cyanoacrylate": "bonding", "epoxy": "bonding", "solvent_weld": "solvent_welding",
                 "heat_weld": "heat_welding", "mechanical": "fastening"}
PRIOR_LABEL = "Physics and skill priors; field-unvalidated in Sozo Lattice v1.2."

_ROOT = Path(__file__).resolve().parents[1]


def load_resins(path: Path | None = None) -> dict[str, dict]:
    with open(path or _ROOT / "data" / "resin_codes.csv", newline="", encoding="utf-8") as f:
        return {r["family"]: r for r in csv.DictReader(f)}


# --- Marking to family -------------------------------------------------------------------------

# Polymers outside the table, and blend partners, that make a marking "Other" (ISO 1043 abbreviations).
OTHER_CODES = {"OTHER", "O", "TPE", "TPU", "TPV", "TPO", "EPDM", "EVA", "PBT", "PPS", "PEEK", "PSU", "PES", "SAN",
               "ASA", "PPO", "PPE", "PU", "PUR", "PLA", "PEI", "PVDF", "PTFE", "SBS", "SEBS", "PBAT", "PCT", "PETG",
               "MABS", "PPA", "PEK", "LCP", "SI", "NBR", "CA", "CAB"}
# What may follow a dash without making a blend: fillers (GF30, MD20, T20) and grades (HD, LD, HI, U, P).
_MODIFIERS = ("GF", "GB", "CF", "MD", "TD", "T", "LLD", "HD", "LD", "HI", "FR", "U", "P", "H", "R", "C", "B", "X")
_RECYCLE_WORDS = {"TRIANGLE", "RECYCLING", "RECYCLE", "NO", "NUMBER", "CODE", "SYMBOL", "RESIN"}


def _family_of_code(token: str, resins: dict[str, dict]) -> str | None:
    for fam, row in resins.items():
        if token in {c.upper() for c in row["codes"].split("|")}:
            return fam
    return None


def _is_modifier(tail: str) -> bool:
    return tail.isdigit() or any(tail == m or (tail.startswith(m) and tail[len(m):].isdigit()) for m in _MODIFIERS)


def family_for_marking(text: str, resins: dict[str, dict] | None = None) -> str | None:
    """Map a moulded marking to a resin family, "Other", or None when nothing readable is there.

    Blends (">PC/ABS<", ">ABS+PC<", ">PP+EPDM<", ">PC-ABS<"), polymers outside the table (">TPE<") and
    triangle 7 alone are "Other", as in the labelling brief. A bare number counts only when the marking is a
    recycling number and nothing else, so stray digits such as "CAV 2" never become a family."""
    resins = resins or load_resins()
    raw = (text or "").upper()
    for ch in "<>()[]{}.,;:#'\"!?*":
        raw = raw.replace(ch, " ")
    if not raw.strip() or "NONE" in raw.split():
        return None
    families: list[str] = []
    others, numbers, words = 0, [], []
    for chunk in raw.replace("+", " ").replace("/", " ").split():
        parts = chunk.split("-")
        if chunk.replace("-", "") in OTHER_CODES and not _family_of_code(chunk, resins):
            others += 1                          # PET-G is PETG, a copolyester outside the table
            continue
        head = _family_of_code(chunk, resins) or _family_of_code(parts[0], resins)
        if head:
            families.append(head)
            for tail in (parts[1:] if not _family_of_code(chunk, resins) else []):
                if not tail or _is_modifier(tail):
                    continue
                fam = _family_of_code(tail, resins)
                if fam:
                    families.append(fam)         # PC-ABS: a blend
                elif tail in OTHER_CODES:
                    others += 1                  # PP-EPDM: a blend with a polymer outside the table
        elif parts[0] in OTHER_CODES:
            others += 1
        elif chunk.isdigit() and len(chunk) <= 2:
            numbers.append(int(chunk))
        elif chunk not in _RECYCLE_WORDS:
            words.append(chunk)
    distinct = set(families)
    if len(distinct) > 1 or (distinct and others):
        return "Other"
    if distinct:
        return families[0]
    if others:
        return "Other"
    if len(numbers) == 1 and not words:          # a recycling number on its own
        n = numbers[0]
        if n == 7:
            return "Other"
        for fam, row in resins.items():
            if row["recycling_number"] != "7" and str(n) in row["recycling_number"].split("|"):
                return fam
    return None


# --- Competence ----------------------------------------------------------------------------------

@dataclass
class Competence:
    domain: str
    alpha: float
    beta: float
    freshness: float

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def lower(self) -> float:
        """Exact 10th percentile of the Beta posterior (a one-sided 90% lower bound)."""
        from scipy.stats import beta as beta_dist
        return float(beta_dist.ppf(0.10, self.alpha, self.beta))


def _age_days(when: str | None, now: datetime) -> float:
    if not when:
        return math.inf
    d = datetime.fromisoformat(when) if "T" in when else datetime.combine(date.fromisoformat(when), datetime.min.time())
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return max(0.0, (now - d).total_seconds() / 86400)


def _survival(age: float) -> float:
    return 0.0 if math.isinf(age) else math.exp(-((age / SKILL_SCALE_DAYS) ** SKILL_SHAPE))


def _events(rec: dict) -> list[dict]:
    if "events" in rec:
        return list(rec["events"])
    when = rec.get("last_practised")
    return ([{"held": True, "date": when}] * int(rec.get("held", 0)) +
            [{"held": False, "date": when}] * int(rec.get("failed", 0)))


def competence(passport: dict, domain: str, now: datetime | None = None) -> Competence:
    now = now or datetime.now(timezone.utc)
    rec = ((passport or {}).get("skills") or {}).get(f"repair.{domain}") or {}
    a, b, newest = KAPPA * PRIOR_Q, KAPPA * (1 - PRIOR_Q), math.inf
    for e in _events(rec):
        age = _age_days(e.get("date"), now)
        newest = min(newest, age)
        if e.get("held"):
            a += _survival(age)
        else:
            b += _survival(age)
    return Competence(domain, a, b, _survival(newest))


def record_outcome(passport: dict, domain: str, held: bool, when: str) -> dict:
    """Return a new passport with one dated outcome added (pure; the caller writes it as a SozoGraph stamp)."""
    if domain not in DOMAINS:
        raise ValueError(f"Unknown skill domain: {domain}")
    skills = dict((passport or {}).get("skills") or {})
    events = _events(skills.get(f"repair.{domain}") or {}) + [{"held": bool(held), "date": when}]
    skills[f"repair.{domain}"] = {"events": events}
    return {**(passport or {}), "skills": skills}


# --- Physics prior and recommendation ----------------------------------------------------------------

_UNKNOWN = {"mechanical": (0.7, "Unknown plastic: a mechanical fix does not depend on what it is."),
            "epoxy": (0.3, "Unknown plastic: test glue on a hidden spot first."),
            "cyanoacrylate": (0.25, "Unknown plastic: test glue on a hidden spot first."),
            "solvent_weld": (0.05, "Unknown plastic: do not use solvents."),
            "heat_weld": (0.05, "Unknown plastic: do not heat it; some plastics release toxic gases.")}


def physics_prior(family: str, method: str, resins: dict[str, dict] | None = None) -> tuple[float, str]:
    """P_phys for a method on a resin family, from published rules (crystallinity, low surface energy)."""
    if method not in METHOD_DOMAIN:
        raise ValueError(f"Unknown method: {method}")
    r = (resins or load_resins()).get(family)
    if r is None:                                  # "Other", "None" or unknown
        return _UNKNOWN[method]
    semi, low_se = r["crystallinity"] == "semicrystalline", r["low_surface_energy"] == "yes"
    if method == "mechanical":
        if family in ("PS", "PMMA"):
            return 0.7, "Brittle plastic: drill pilot holes slowly and do not overtighten."
        return 0.85, "Screws, brackets or clips do not depend on the plastic bonding."
    if method == "solvent_weld":
        if semi:
            return 0.05, "Semicrystalline plastics resist solvents at room temperature."
        return 0.75, "Amorphous plastic: a matched solvent cement can fuse it. Ventilate well."
    if method == "heat_weld":
        if family == "PVC":
            return 0.0, "Do not heat PVC: it releases hydrogen chloride gas."
        return 0.6, "Thermoplastics fuse with heat when both sides are the same plastic. Ventilate well."
    if low_se:
        return 0.15, "Low surface energy: glue barely wets it without a primer or flame treatment."
    return (0.6 if method == "epoxy" else 0.5), "Glue wets this plastic; joint strength depends on surface prep."


_STEPS = {
    "cyanoacrylate": ["Clean with alcohol and lightly sand both faces.", "Test on a hidden spot first.",
                      "Hold firmly for the time on the label; full strength takes about a day."],
    "epoxy": ["Clean with alcohol and sand both faces.", "Mix the exact ratio on the pack.",
              "Clamp and leave for the full cure time."],
    "solvent_weld": ["Work outside or by an open window.", "Test the cement on a hidden spot first.",
                     "Press the parts together and leave them clamped until fully set."],
    "heat_weld": ["Practise on an offcut of the same plastic.", "Ventilate well and keep the heat low and moving."],
    "mechanical": ["Measure twice and mark before drilling.", "Drill a pilot hole and check the fit before tightening."],
}


def recommend(family: str, passport: dict, now: datetime | None = None) -> dict:
    """Rank repair methods by P_phys x the 10th percentile of the person's competence in that skill."""
    rows = []
    for method, domain in METHOD_DOMAIN.items():
        p_phys, why = physics_prior(family, method)
        comp = competence(passport, domain, now)
        steps = []
        if p_phys < 0.3:
            steps.append("Not recommended for this plastic.")
        elif comp.mean < 0.6 or comp.freshness < 0.5:
            steps += _STEPS[method]
        rows.append({"method": method, "skill_domain": domain, "p_phys": round(p_phys, 3),
                     "competence_p10": round(comp.lower, 3), "competence_mean": round(comp.mean, 3),
                     "skill_freshness": round(comp.freshness, 3),
                     "ranking_score": round(p_phys * comp.lower, 3), "why": why, "extra_steps": steps})
    rows.sort(key=lambda r: r["ranking_score"], reverse=True)
    return {"family": family, "label": PRIOR_LABEL,
            "score_note": "ranking_score = P_phys x 10th percentile of competence: an ordering, not a success rate.",
            "methods": rows}
