"""Bridge from Sozo Lattice to a SozoGraph passport: per-person repair competence and adapted guidance.

SozoGraph 0.4 scores agents with a Beta posterior per (agent, domain) and ages claims with Weibull
survival. The bridge applies the same maths to a person's repair skills:

- Each skill domain (bonding, solvent_welding, heat_welding, fastening, sewing, soldering) holds a Beta
  posterior from repair outcomes the person reported (held = success, failed = failure), starting from a
  weak prior of KAPPA pseudo-observations at PRIOR_Q.
- Evidence fades with Weibull survival since the person last practised the skill, so stale skill drifts
  back toward the prior.
- P(hold) = P_phys(material, method) x P_exec(competence). Both factors are priors in v1.2: P_phys is a
  published rule table, and P_exec has never been fitted to real outcomes. Every recommendation says so.

Passport shape (a section of a SozoGraph passport, stored as claims of kind "skill"):
  {"skills": {"repair.bonding": {"held": 3, "failed": 1, "last_practised": "2026-11-02"}, ...}}
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

KAPPA = 4.0          # prior strength in pseudo-observations, as in SozoGraph trust.py
PRIOR_Q = 0.5        # a first-timer is a coin flip until outcomes say otherwise
SKILL_SCALE_DAYS = 365.0   # Weibull scale for an unpractised repair skill
SKILL_SHAPE = 1.0
LOWER_Z = 1.2816     # one-sided 90% lower bound

DOMAINS = ("bonding", "solvent_welding", "heat_welding", "fastening", "sewing", "soldering")
METHOD_DOMAIN = {"cyanoacrylate": "bonding", "epoxy": "bonding", "solvent_weld": "solvent_welding",
                 "heat_weld": "heat_welding", "mechanical": "fastening"}
PRIOR_LABEL = "Physics and skill priors; field-unvalidated in Sozo Lattice v1.2."

_ROOT = Path(__file__).resolve().parents[1]


def load_resins(path: Path | None = None) -> dict[str, dict]:
    with open(path or _ROOT / "data" / "resin_codes.csv", newline="", encoding="utf-8") as f:
        return {r["family"]: r for r in csv.DictReader(f)}


def family_for_marking(text: str, resins: dict[str, dict] | None = None) -> str | None:
    """Map a moulded marking (">PP-GF30<", "triangle 2 HDPE", "5") to a resin family."""
    resins = resins or load_resins()
    t = (text or "").upper().replace(">", " ").replace("<", " ").replace("-", " ").replace("/", " ")
    tokens = set(t.split())
    best, best_len = None, 0
    for fam, row in resins.items():
        for code in row["codes"].split("|"):
            parts = code.upper().replace("-", " ").split()
            if parts and all(p in tokens for p in parts) and len(code) > best_len:
                best, best_len = fam, len(code)
    if best:
        return best
    for fam, row in resins.items():               # a bare recycling number
        if row["recycling_number"] != "7" and any(n in tokens for n in row["recycling_number"].split("|")):
            return fam
    return None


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
        """Normal approximation to the one-sided 90% lower bound of the Beta posterior."""
        n = self.alpha + self.beta
        sd = math.sqrt(self.mean * (1 - self.mean) / (n + 1))
        return max(0.0, self.mean - LOWER_Z * sd)


def _age_days(last: str | None, now: datetime) -> float:
    if not last:
        return math.inf
    d = datetime.fromisoformat(last) if "T" in last else datetime.combine(date.fromisoformat(last), datetime.min.time())
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return max(0.0, (now - d).total_seconds() / 86400)


def competence(passport: dict, domain: str, now: datetime | None = None) -> Competence:
    now = now or datetime.now(timezone.utc)
    rec = ((passport or {}).get("skills") or {}).get(f"repair.{domain}") or {}
    held, failed = float(rec.get("held", 0)), float(rec.get("failed", 0))
    age = _age_days(rec.get("last_practised"), now)
    fresh = 0.0 if math.isinf(age) else math.exp(-((age / SKILL_SCALE_DAYS) ** SKILL_SHAPE))
    return Competence(domain, KAPPA * PRIOR_Q + fresh * held, KAPPA * (1 - PRIOR_Q) + fresh * failed, fresh)


def record_outcome(passport: dict, domain: str, held: bool, when: str) -> dict:
    """Return a new passport with one repair outcome added (pure function; the caller writes it as a stamp)."""
    if domain not in DOMAINS:
        raise ValueError(f"Unknown skill domain: {domain}")
    skills = dict((passport or {}).get("skills") or {})
    rec = dict(skills.get(f"repair.{domain}") or {"held": 0, "failed": 0})
    rec["held" if held else "failed"] = rec.get("held" if held else "failed", 0) + 1
    rec["last_practised"] = max(filter(None, [rec.get("last_practised"), when]))
    skills[f"repair.{domain}"] = rec
    return {**(passport or {}), "skills": skills}


def physics_prior(family: str, method: str, resins: dict[str, dict] | None = None) -> tuple[float, str]:
    """P_phys for a method on a resin family, from published rules (crystallinity, low surface energy)."""
    r = (resins or load_resins())[family]
    semi, low_se = r["crystallinity"] == "semicrystalline", r["low_surface_energy"] == "yes"
    if method == "mechanical":
        return 0.85, "Screws, brackets or clips do not depend on the plastic bonding."
    if method == "solvent_weld":
        if semi:
            return 0.05, "Semicrystalline plastics resist solvents at room temperature."
        return 0.75, "Amorphous plastic: a matched solvent cement can fuse it."
    if method == "heat_weld":
        return 0.6, "Thermoplastics fuse with heat when both sides are the same plastic."
    if method in ("cyanoacrylate", "epoxy"):
        if low_se:
            return 0.15, "Low surface energy: glue barely wets it without a primer or flame treatment."
        return (0.6 if method == "epoxy" else 0.5), "Glue wets this plastic; joint strength depends on surface prep."
    raise ValueError(f"Unknown method: {method}")


def recommend(family: str, passport: dict, now: datetime | None = None) -> dict:
    """Rank repair methods by P(hold) = P_phys x P_exec, using the lower bound of the person's competence."""
    rows = []
    for method, domain in METHOD_DOMAIN.items():
        p_phys, why = physics_prior(family, method)
        comp = competence(passport, domain, now)
        p_exec = comp.lower
        steps = []
        if p_phys < 0.3:
            steps.append("Not recommended for this plastic.")
        elif comp.mean < 0.6 or comp.freshness < 0.5:
            steps += ["Practise on a hidden spot or offcut first.", "Clean and roughen both surfaces, then dry fully.",
                      "Measure twice before cutting or drilling; check the fit dry before committing."]
            if domain in ("bonding", "solvent_welding"):
                steps.append("Clamp and leave for the full cure time on the label.")
        rows.append({"method": method, "skill_domain": domain, "p_phys": round(p_phys, 3),
                     "p_exec_lower": round(p_exec, 3), "p_hold": round(p_phys * p_exec, 3),
                     "competence_mean": round(comp.mean, 3), "skill_freshness": round(comp.freshness, 3),
                     "why": why, "extra_steps": steps})
    rows.sort(key=lambda r: r["p_hold"], reverse=True)
    return {"family": family, "label": PRIOR_LABEL, "methods": rows}
