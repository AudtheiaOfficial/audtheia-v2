"""Audtheia V2 desktop web backend.

Path: audtheia/app/server.py

The desktop hub serves a small local web application over the loopback
interface. This module builds that backend: a FastAPI application whose
endpoints read the authoritative record and expose the desktop controls the
interface needs. It talks to the database only through the data-access layer,
so the storage contract stays in one place, and it reaches the report generator
only through that module's public entry point.

Design commitments:

  - Local only. The server binds to the host and port in the configuration,
    which default to the loopback address. There is no cloud dependency, no
    content delivery network, and no outbound call at request time.

  - Provenance survives the wire. Every value the database stores with a source
    and a status is returned with that source and status intact, so the
    interface can show measured and inferred data as distinctly as the record
    keeps them. Candidate patterns from the longitudinal pass are returned under
    an explicit hypothesis framing, never as findings.

  - Read first. The endpoints in this backend serve the record and expose the
    two desktop controls that are not reads: pausing or resuming a longitudinal
    pass, and asking for a report to be produced. Editing configuration is a
    read-only view here; a guarded write path is a separate, dedicated addition.

  - Nothing is scheduled here. A report is produced only when asked for, as a
    background task so the request returns at once. The scheduler that runs
    reports and the longitudinal pass on a cadence lives elsewhere.

The web framework is imported inside the application factory, not at module
import, so this file imports cleanly with the framework absent; only building or
running the application requires it. That keeps the module importable for tests
and tooling that do not need a live server.
"""

import copy
import importlib.util
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from audtheia.analysis import verdicts as _verdicts


# The single URL prefix every API route sits under, kept in one place so it is
# never spelled out ad hoc.
API_PREFIX = "/api"

# Keys whose values are blanked before configuration is returned, in case a
# deployment ever placed a secret inline rather than in the separate secrets
# file. The committed configuration holds no secrets, so this is defense in
# depth, not the primary boundary.
_REDACT_KEYS = frozenset({"password", "secret", "token", "api_key", "apikey", "credential"})

# The framing every candidate pattern is returned under, matching how the record
# stores it: a hypothesis, never an established finding.
_HYPOTHESIS_FRAMING = "candidate_hypothesis"

# A skill's type sets which tier evaluates it, and it is the one field the
# storage layer constrains, so the backend validates it against the same two
# values the schema accepts before a write is attempted.
SKILL_TIERS = ("deterministic_flag", "interpretive")

# Upper bounds on the length of each authored skill field. A skill is a short,
# human-written rule, so these are generous limits that stop an accidental paste
# of a whole document from being stored, not a policy on wording.
_SKILL_TITLE_MAX = 200
_SKILL_TEXT_MAX = 4000


# The three-way correction vocabulary, matching the CHECK constraint on
# observation_corrections. Kept here so a request is refused with a clear
# message before it reaches the database rather than as a constraint failure.
_CORRECTION_VERDICTS = ("confirm", "relabel", "reject")

# The per-frame review vocabulary, mirrored here so a request is refused with a
# clear message before it reaches the frame_review CHECK constraint. 'cleared'
# retracts an earlier verdict, returning a frame to unreviewed.
_FRAME_REVIEW_VERDICTS = ("accurate", "inaccurate", "cleared")

# Until the application has user accounts, every correction is attributed to a
# single generic expert. The column is NOT NULL because an anonymous
# identification is not reviewable, and this is the honest placeholder rather
# than a fabricated identity.
_DEFAULT_CORRECTOR = "expert"
_CHART_UPLOAD_MAX_COUNT = 80
_CHART_UPLOAD_MAX_BYTES = 4 * 1024 * 1024

# The prebuilt taxonomic index, written beside the shipped backbone by
# scripts/build_gbif_index.py.
_GBIF_INDEX_FILENAME = "index.db"

# A correction search box is read at a glance, so more rows than this would be
# scrolled past rather than considered.
_SPECIES_SEARCH_LIMIT = 20

# The species-data setup steps (building the taxonomic index, fetching per-species
# reference data) run for minutes, so a request cannot wait for them. Each runs in
# a background worker whose progress is held in this in-process registry and read
# back by a status endpoint the interface polls. The registry is process-local and
# the app is a single local process, so a plain lock is all the coordination
# needed. Nothing here is persisted: a job's state lives only for the run.
_jobs: dict = {}
_jobs_lock = threading.Lock()

# A test seam for the reference fetch, so the online GBIF and IUCN calls can be
# replaced by a stand-in client in a check. None in normal use, where the fetch
# script makes real calls under the user's own credentials.
_species_fetch_client_factory = None


def _job_snapshot(name: str) -> dict:
    """The current state of one background job, or an idle marker."""
    with _jobs_lock:
        job = _jobs.get(name)
        return dict(job) if job else {"status": "idle"}


def _start_background_job(name: str, target) -> bool:
    """Start one named background job unless it is already running.

    `target` is called in a worker thread with a single `update(**fields)`
    callback it uses to report progress into the job's state. A clean return
    marks the job done and stores its result; a raised exception marks it failed
    and stores the message, so the interface can show either without the request
    that started it having waited.
    """
    with _jobs_lock:
        existing = _jobs.get(name)
        if existing and existing.get("status") == "running":
            return False
        _jobs[name] = {
            "status": "running",
            "started_at": _utc_now_iso(),
            "finished_at": None,
            "message": "starting",
            "progress": None,
            "result": None,
            "error": None,
        }

    def _update(**fields) -> None:
        with _jobs_lock:
            if name in _jobs:
                _jobs[name].update(fields)

    def _run() -> None:
        try:
            result = target(_update)
            _update(status="done", finished_at=_utc_now_iso(), progress=1.0,
                    message="finished", result=result)
        except Exception as exc:  # noqa: BLE001 - reported to the interface as a failed job
            _update(status="error", finished_at=_utc_now_iso(), error=str(exc))

    threading.Thread(target=_run, name="audtheia-job-" + name, daemon=True).start()
    return True


def _load_script_module(settings, module_name: str):
    """Import one script from the repository's scripts directory by file path.

    The setup scripts are plain modules rather than an installed package, so this
    loads one by its path. The scripts directory ships alongside the audtheia
    package, so it is found relative to this module first (audtheia/app -> the
    repository root -> scripts), which holds whether the app runs from the source
    tree or a copy and does not depend on the scripts directory being on
    sys.path. The configured repository root is a fallback.
    """
    candidates = [
        Path(__file__).resolve().parents[2] / "scripts" / (module_name + ".py"),
        Path(settings.repo_root) / "scripts" / (module_name + ".py"),
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"the setup script {module_name}.py was not found (looked in {candidates[0].parent})")
    spec = importlib.util.spec_from_file_location("audtheia_script_" + module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _backbone_file(settings) -> Path:
    """The shipped GBIF backbone export the taxonomic index is built from."""
    return Path(settings.path("gbif_backbone_path")) / "simple.txt"


def _index_name_count(index_path: Path) -> Optional[int]:
    """How many names a built index holds, or None if it cannot be read."""
    if not index_path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
        try:
            return conn.execute("SELECT COUNT(*) FROM taxon_index").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        return None


class BackendError(RuntimeError):
    """A backend operation failed for a reason the operator should see."""


class BackendDependencyError(BackendError):
    """The web framework needed to build or run the app is not installed."""


class SettingsUpdateError(BackendError):
    """A requested configuration change is not allowed or not valid.

    Raised while a settings edit is being checked, before anything is written,
    so a rejected change leaves the saved configuration untouched. The route
    turns this into a clear client error rather than a server fault.
    """


# ===========================================================================
# Helpers that shape database rows into responses without losing provenance
# ===========================================================================


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _redact(value: Any) -> Any:
    """Return a copy of a configuration value with any secret-like field blanked."""
    if isinstance(value, dict):
        out = {}
        for key, inner in value.items():
            if isinstance(key, str) and key.lower() in _REDACT_KEYS and inner not in (None, ""):
                out[key] = "***redacted***"
            else:
                out[key] = _redact(inner)
        return out
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _gbif_index_path(settings) -> Path:
    """Where the prebuilt taxonomic index lives, following the configured backbone."""
    return Path(settings.path("gbif_backbone_path")) / _GBIF_INDEX_FILENAME


def _resolve_usage_key(settings, usage_key: str) -> Optional[dict]:
    """Resolve a usage key to the accepted taxon it names, or None if unknown.

    A key that the interface offered can still be a synonym, so this follows
    accepted_key to the taxon the record should actually carry. That means an
    expert can search under the name they know and the database still ends up
    with one name per organism rather than a scatter of historical ones.

    Returns None rather than raising for an unknown key, so the caller decides
    whether that is a client error or a missing index.
    """
    index_path = _gbif_index_path(settings)
    if not index_path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT usage_key, canonical_name, scientific_name, status, accepted_key "
            "FROM taxon_index WHERE usage_key = ?",
            (str(usage_key),),
        ).fetchone()
        if row is None:
            return None
        if row["status"] != "ACCEPTED" and row["accepted_key"]:
            accepted = conn.execute(
                "SELECT usage_key, canonical_name, scientific_name FROM taxon_index "
                "WHERE usage_key = ?",
                (row["accepted_key"],),
            ).fetchone()
            if accepted is not None:
                row = accepted
    except sqlite3.Error:
        return None
    finally:
        conn.close()

    # The snapshot the name resolved against, so a later backbone revision can
    # be told apart from the taxonomy in force when the call was made.
    try:
        snapshot = datetime.fromtimestamp(
            index_path.stat().st_mtime, tz=timezone.utc
        ).strftime("%Y-%m-%d")
    except OSError:
        snapshot = None

    return {
        "usage_key": row["usage_key"],
        "scientific_name": row["canonical_name"],
        "snapshot_date": snapshot,
    }


def _frame_pattern(pattern: dict, supporting_ids: Optional[list] = None) -> dict:
    """Return a pattern row with the explicit hypothesis framing attached.

    The stored row already carries data_source 'dream' and the full statistic
    line; this adds a plain framing field and, when asked, the identifiers of
    the events the candidate rests on, so a consumer cannot present it as more
    than a hypothesis.
    """
    out = dict(pattern)
    out["framing"] = _HYPOTHESIS_FRAMING
    if supporting_ids is not None:
        out["supporting_observation_ids"] = supporting_ids
    return out


def _has_gps(observation: dict) -> bool:
    return observation.get("gps_latitude") is not None or observation.get("gps_longitude") is not None


def _taxon_key(detection: dict, book=None) -> Optional[str]:
    """The key a taxon is counted under: its identity when a book is given, else its label as written."""
    if book is not None:
        ident = book.identify(detection)
        return ident["key"] if ident else None
    return detection.get("gbif_usage_key") or detection.get("common_name") or detection.get("scientific_name")


def _compute_analytics(db, *, station_id, since, until, book=None) -> dict:
    """Derive biodiversity summaries from the records in a window.

    These are computations over stored detections, not new measurements, and are
    labeled as derived. Detection counts are raw; an effort-normalized rate is
    not asserted here, matching how the record leaves rigorous rarity to a
    downstream measured statistic. With a taxon book, taxa are counted one
    identity per species, and verification is counted per gate, never pooled.
    """
    from audtheia.analysis import verdicts

    observations = db.list_observations(station_id=station_id, since=since, until=until)
    total = len(observations)
    by_trigger: dict = {}
    by_qc: dict = {}
    by_modality = {"vision": 0, "audio": 0}
    taxon_events: dict = {}
    idents: dict = {}
    pairs: list = []

    for obs in observations:
        by_trigger[obs.get("trigger_source") or "unknown"] = by_trigger.get(obs.get("trigger_source") or "unknown", 0) + 1
        by_qc[obs.get("qc_state") or "unknown"] = by_qc.get(obs.get("qc_state") or "unknown", 0) + 1
        pairs.append((obs, db.get_observation_verification(obs["id"])))
        seen: set = set()
        for det in db.list_child_detections(obs["id"]):
            by_modality[det.get("modality", "vision")] = by_modality.get(det.get("modality", "vision"), 0) + 1
            key = _taxon_key(det, book)
            if book is not None and key:
                idents.setdefault(key, book.identify(det))
            if key and key not in seen:
                seen.add(key)
                taxon_events[key] = taxon_events.get(key, 0) + 1

    names = {k: book.describe(i) for k, i in idents.items()} if book is not None else {}
    return {
        "provenance": "derived",
        "note": "computed from the records in this window; not a new measurement",
        "window": {"station_id": station_id, "since": since, "until": until},
        "total_events": total,
        "species_richness": len(taxon_events),
        "unresolved_taxa": sorted(k for k, d in names.items() if d.get("unresolved")),
        # Verification per gate. The two-model check and the acoustic confidence
        # gate are different claims, so no pooled verified count is reported.
        "verification_by_gate": verdicts.split_counts(pairs),
        "events_by_trigger_source": by_trigger,
        "events_by_qc_state": by_qc,
        "detections_by_modality": by_modality,
        "taxon_event_counts": taxon_events,
        "taxa": names,
    }


_CONF_BANDS = ("0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0")


def _compute_audit(db, *, station_id, since, until, book=None) -> dict:
    """Derive an audit view of the record.

    Four questions a reviewer will ask, answered from stored rows only: how often
    the desktop verifier agreed with the field station's call, what quality
    control did and why it deferred anything, how confident the models were, and
    which model and data-snapshot versions produced the record.

    Every figure here is a count or an average over rows that were already
    written. Nothing is a new measurement and nothing is inferred, so these
    numbers can be quoted directly as evidence of how the system behaved.
    """
    observations = db.list_observations(station_id=station_id, since=since, until=until)
    total = len(observations)

    # The two-model check and the acoustic confidence gate are counted apart, and
    # a verdict recorded while no verification model was configured is counted as
    # not run, so agreement and frame figures describe only real second-model checks.
    verification = {
        "gate": "two_model_check",
        "with_verdict": 0, "verified": 0, "agree": 0, "disagree": 0,
        "not_comparable": 0, "frames_scored": 0, "frames_in_agreement": 0,
        "not_run": 0,
    }
    acoustic_gate = {"gate": "acoustic_confidence_gate", "events": 0, "cleared": 0, "not_cleared": 0}
    verifier_confidence: list = []
    by_state: dict = {}
    by_reason: dict = {}
    confidence: dict = {"vision": [], "audio": []}
    versions: dict = {
        "screening_model_version": {}, "acoustic_model_version": {},
        "rfdetr_version": {}, "gbif_snapshot_date": {}, "iucn_fetch_date": {},
    }
    periods: dict = {}

    # Expert corrections are a separate, human-sourced producer and are counted on
    # their own line, never folded into the automated verifier's numbers, because a
    # human confirmation and a machine re-score are different claims with different
    # provenance. "targets" counts distinct corrected targets (a whole event, or one
    # box inside a multi-taxon event); "observations_with_correction" counts events
    # carrying any expert verdict. "available" is False only when the database
    # predates the corrections table, which is a database waiting to be migrated
    # rather than a fault, and reads as "no corrections yet".
    expert: dict = {
        "observations_with_correction": 0, "confirm": 0, "relabel": 0,
        "reject": 0, "targets": 0, "available": True,
    }

    def _bump(bucket: dict, value) -> None:
        bucket_key = value if value not in (None, "") else "not stated"
        bucket[bucket_key] = bucket.get(bucket_key, 0) + 1

    for obs in observations:
        by_state[obs.get("qc_state") or "unknown"] = by_state.get(obs.get("qc_state") or "unknown", 0) + 1
        if obs.get("qc_reason"):
            by_reason[obs["qc_reason"]] = by_reason.get(obs["qc_reason"], 0) + 1
        for key in ("screening_model_version", "acoustic_model_version", "gbif_snapshot_date", "iucn_fetch_date"):
            _bump(versions[key], obs.get(key))

        # Grouped by calendar month, which is coarse enough to be readable and
        # fine enough to show a drift in confidence over a deployment.
        period = (obs.get("first_seen") or "")[:7] or "unknown"
        cell = periods.setdefault(period, {"period": period, "events": 0, "verified": 0, "acoustic_cleared": 0,
                                           "sum": 0.0, "n": 0})
        cell["events"] += 1

        verdict = db.get_observation_verification(obs["id"])
        state = _verdicts.classify(obs, verdict)
        if state["gate"] == _verdicts.GATE_ACOUSTIC:
            if verdict:
                acoustic_gate["events"] += 1
                if verdict.get("verified"):
                    acoustic_gate["cleared"] += 1
                    cell["acoustic_cleared"] += 1
                else:
                    acoustic_gate["not_cleared"] += 1
            verdict = None
        elif state["state"] == "not_run":
            verification["not_run"] += 1
            verdict = None
        if verdict:
            verification["with_verdict"] += 1
            if verdict.get("verified"):
                verification["verified"] += 1
                cell["verified"] += 1
            agrees = verdict.get("rfdetr_agrees_with_field")
            if agrees == 1:
                verification["agree"] += 1
            elif agrees == 0:
                verification["disagree"] += 1
            else:
                # No field label to compare against.
                verification["not_comparable"] += 1
            verification["frames_scored"] += int(verdict.get("frames_scored") or 0)
            verification["frames_in_agreement"] += int(verdict.get("frames_in_agreement") or 0)
            if verdict.get("rfdetr_confidence") is not None:
                verifier_confidence.append(float(verdict["rfdetr_confidence"]))
            _bump(versions["rfdetr_version"], verdict.get("rfdetr_version"))

        for det in db.list_child_detections(obs["id"]):
            value = det.get("confidence")
            if value is None:
                continue
            modality = det.get("modality") or "vision"
            confidence.setdefault(modality, []).append(float(value))
            cell["sum"] += float(value)
            cell["n"] += 1

        # The current expert position on each corrected target in this event. Rows
        # come back newest first, so the first verdict seen for a target is the one
        # that currently stands; a corrector who changed their mind is counted once.
        if expert["available"]:
            try:
                rows = db.corrections_for_observation(obs["id"])
            except sqlite3.OperationalError:
                expert["available"] = False
                rows = []
            latest_by_target: dict = {}
            for row in rows:
                target = row.get("detection_id")
                if target not in latest_by_target:
                    latest_by_target[target] = row.get("verdict")
            if latest_by_target:
                expert["observations_with_correction"] += 1
                for verdict in latest_by_target.values():
                    if verdict in ("confirm", "relabel", "reject"):
                        expert[verdict] += 1
                        expert["targets"] += 1

    def _stats(values: list) -> dict:
        if not values:
            return {"n": 0, "mean": None, "min": None, "max": None}
        return {"n": len(values), "mean": sum(values) / len(values), "min": min(values), "max": max(values)}

    # A coarse histogram, so the shape of the distribution is visible and not
    # only its average: a mean of 0.7 built from many 0.4s and 0.95s is a very
    # different picture from one built from consistent 0.7s.
    buckets = {band: 0 for band in _CONF_BANDS}
    for values in confidence.values():
        for value in values:
            buckets[_CONF_BANDS[min(int(value * 5), 4)]] += 1

    verification["frame_agreement_fraction"] = (
        verification["frames_in_agreement"] / verification["frames_scored"]
        if verification["frames_scored"] else None
    )
    verification["mean_verifier_confidence"] = (
        sum(verifier_confidence) / len(verifier_confidence) if verifier_confidence else None
    )

    trend = []
    for key in sorted(periods):
        cell = periods[key]
        trend.append({
            "period": cell["period"], "events": cell["events"], "verified": cell["verified"],
            "acoustic_cleared": cell["acoustic_cleared"],
            "mean_confidence": (cell["sum"] / cell["n"]) if cell["n"] else None,
        })

    return {
        "provenance": "derived",
        "note": "counts and averages over rows already stored; not a new measurement and not an inference",
        "window": {"station_id": station_id, "since": since, "until": until},
        "events": total,
        "verification": verification,
        "acoustic_gate": acoustic_gate,
        "expert": expert,
        "qc": {"by_state": by_state, "by_reason": by_reason},
        "confidence": {"by_modality": {k: _stats(v) for k, v in confidence.items()}, "buckets": buckets},
        "versions": versions,
        "trend": trend,
        # The inferred model-trust layer: per-species accuracy and per-model
        # rollups. Computed over the whole expert-reviewed record and clearly
        # labelled inferred and cumulative, so it stands apart from the windowed,
        # measured counts above and is never mistaken for one of them. Counted
        # one identity per species when a taxon book is given.
        "model_trust": (_trust_by_identity(db, book) if book is not None else db.model_trust_snapshot()),
    }


def _trust_by_identity(db, book) -> dict:
    from audtheia.analysis.taxa import trust_snapshot_by_identity

    return trust_snapshot_by_identity(db, book)


def _event_trust(obs: dict, children: list, index: dict) -> dict:
    """Model trust for one observation, an inferred value, or an honest absence.

    Model trust is ``D * Acc(s, M)``: how strongly the event was detected, times
    how reliably the model that produced the headline call gets that species
    right. ``D`` is salience's exact detection evidence, ``1 - (1 - C)(1 - A)``,
    reused here so this never re-derives or alters it. ``C`` is the strongest
    visual confidence in the event and ``A`` the strongest acoustic one, each 0
    when that channel did not fire, so a single-modality event degrades to the
    live channel and a corroborated one is scored higher.

    The species and model are taken from the event's highest-confidence
    identified detection, which is the call a card headlines and a reviewer
    judges; its modality selects the screening or acoustic model version. When
    the species has no expert reviews under that model, ``Acc`` is not
    computable, so Model trust is returned as not computable with its reason
    rather than as a fabricated number. Every value carries the model tag and the
    inference provenance.
    """
    from audtheia.analysis.model_trust import (
        distinct_species as _distinct_species,
        event_trust as _event_trust_value,
    )
    from audtheia.pipeline.salience import detection_evidence as _detection_evidence

    def _strongest(dets) -> float:
        vals = [float(c["confidence"]) for c in dets if c.get("confidence") is not None]
        return max(vals) if vals else 0.0

    vision = [c for c in children if (c.get("modality") or "vision") == "vision"]
    audio = [c for c in children if c.get("modality") == "audio"]
    c_eff = _strongest(vision)
    a_eff = _strongest(audio)
    evidence = _detection_evidence(c_eff, a_eff)

    # A taxon is identified by its backbone key, then its scientific name, then the
    # model's class label, exactly as the accuracy layer keys it, so a class-label
    # detection that never matched the backbone is still scored.
    identified = [
        c for c in children
        if (c.get("gbif_usage_key") or c.get("scientific_name") or c.get("common_name"))
    ]
    if not identified:
        return {
            "computable": False,
            "provenance": "inferred",
            "reason": "this event has no identified species, so it cannot be scored",
            "detection_evidence": evidence,
            "c_eff": c_eff,
            "a_eff": a_eff,
        }

    # A multi-species event is its own state, distinct from an unreviewed one. Model
    # trust is a per-species score, so an event carrying more than one taxon cannot
    # be reduced to a single number without misrepresenting the others. It is shown
    # as "multiple species" rather than a value or a bare "not yet rated".
    species = _distinct_species(children)
    if len(species) > 1:
        return {
            "computable": False,
            "provenance": "inferred",
            "multiple_species": True,
            "reason": "this event carries more than one species, so a single model-trust score would represent only one of them; review each species to rate them",
            "species_labels": [s["label"] for s in species],
            "detection_evidence": evidence,
            "c_eff": c_eff,
            "a_eff": a_eff,
        }

    rep = max(identified, key=lambda c: (c.get("confidence") or 0.0))
    modality = rep.get("modality") or "vision"
    model_version = (
        obs.get("acoustic_model_version") if modality == "audio"
        else obs.get("screening_model_version")
    )
    species_key = rep.get("gbif_usage_key") or rep.get("scientific_name") or rep.get("common_name")
    species_label = rep.get("scientific_name") or rep.get("common_name") or species_key
    accuracy = index.get((model_version, species_key))

    result = {
        "provenance": "inferred",
        "model_version": model_version,
        "species_key": species_key,
        "species_label": species_label,
        "detection_evidence": evidence,
        "c_eff": c_eff,
        "a_eff": a_eff,
    }
    if accuracy is None:
        result["computable"] = False
        result["reason"] = "no expert reviews yet for this species under this model"
        return result
    result["computable"] = True
    result["accuracy"] = accuracy
    result["value"] = _event_trust_value(c_eff, a_eff, accuracy)
    return result


def _llm_directory(settings) -> Path:
    """The folder that holds the desktop language models.

    The configured desktop model path may name the folder itself (the common
    case) or a single model file; either way the folder is where installed
    models are listed and where a person drops a new one.
    """
    configured = settings.raw.get("desktop_models", {}).get("llm", {}).get("path")
    if not configured:
        return Path(settings.repo_root) / "models" / "llm"
    p = Path(configured)
    if not p.is_absolute():
        p = Path(settings.repo_root) / p
    return p if p.is_dir() else p.parent


def _list_gguf_models(settings) -> list:
    """Every GGUF model file installed in the language-model folder, by name."""
    directory = _llm_directory(settings)
    if not directory.is_dir():
        return []
    out = []
    for f in sorted(directory.glob("*.gguf")):
        try:
            size = f.stat().st_size
        except OSError:
            size = None
        out.append({"name": f.name, "size_bytes": size})
    return out


def _active_llm_name(settings) -> Optional[str]:
    """The model the desktop would load now.

    A configured path that names a file selects that file. A path that names the
    folder falls back to the first model by name, which is the same rule the
    model loader applies, so what the interface shows as active is what actually
    runs. No model present means nothing is active.
    """
    configured = settings.raw.get("desktop_models", {}).get("llm", {}).get("path")
    if configured:
        p = Path(configured)
        if not p.is_absolute():
            p = Path(settings.repo_root) / p
        if p.is_file():
            return p.name
    models = _list_gguf_models(settings)
    return models[0]["name"] if models else None


def _llm_runtime_available() -> bool:
    """Whether the language-model runtime is importable, without importing it.

    Checked through the import system's spec lookup so the heavy runtime is not
    loaded just to report that it is present.
    """
    import importlib.util

    return importlib.util.find_spec("llama_cpp") is not None


# A short, plain-language pointer for the one failure a person cannot fix by
# themselves: the model runtime was installed for a different processor type, so
# it cannot start. The exact commands live in the guide, not in the interface, so
# the panel stays calm and readable.
_LLM_CPU_REMEDY = (
    "This is a one-time setup step, not a problem with your data. The model "
    "runtime was installed for a different processor type, so it cannot start on "
    "this computer. Installing a matching build fixes it; the exact steps are in "
    "docs/language-model.md."
)


def _llm_status(settings) -> dict:
    """A calm, plain-language readiness status for the desktop language model.

    The language model is optional enrichment: the whole platform runs without it.
    So this never alarms. It reports one of a few friendly states without loading
    the model (loading is slow): the runtime is missing, no model is present yet,
    a model is present and will load on the next run, or, in the one case a person
    truly cannot self-diagnose, the runtime does not match this computer's
    processor and the guide has the fix. Raw error codes and build flags stay in
    the log and the guide, never in the panel.
    """
    if not _llm_runtime_available():
        return {
            "status": "runtime_missing",
            "message": ("The optional language model is not set up yet, so interpretation and narration "
                        "are off. Everything else works without it."),
            "remedy": "To turn it on, install the runtime: pip install llama-cpp-python. Then drop a .gguf model into the folder below and reload.",
        }
    if not _active_llm_name(settings):
        return {
            "status": "no_model",
            "message": "No language model is set up yet, so interpretation and narration are off.",
            "remedy": "Drop a .gguf model file into the language-model folder shown below, then reload to turn it on.",
        }

    # A model is present. The only failure worth surfacing here is the one a
    # person cannot decode alone: the runtime does not match this CPU. Any other
    # recorded error (for example a stale "no model configured" from before a
    # model was placed) is not shown, because the model is present now and will be
    # tried again on the next run; the detail stays in the log.
    try:
        from audtheia.app.orchestrator import last_llm_error
        recorded = (last_llm_error() or "").lower()
    except Exception:  # noqa: BLE001 - status must never fail because of an import
        recorded = ""
    if any(k in recorded for k in ("0xc000001d", "illegal instruction", "1073741795")):
        return {
            "status": "cpu_incompatible",
            "message": "The model is installed but could not start on this computer's processor.",
            "remedy": _LLM_CPU_REMEDY,
        }

    return {
        "status": "model_present",
        "message": "The language model is set. It loads the next time the desktop runs verification or the longitudinal pass.",
        "remedy": "",
    }


# The header written into the local override file, so a person who opens it
# knows what it is and why their paths are in it rather than in the main file.
_LOCAL_OVERRIDES_COMMENT = (
    "Machine-specific absolute paths for this computer only. Written "
    "automatically. This file is excluded from version control so that an "
    "account name, home directory, or drive letter is never published. Edit "
    "config/settings.json for anything that describes the deployment rather "
    "than this machine."
)


def _write_json_atomically(target: Path, payload: dict, prefix: str) -> None:
    """Replace a JSON file in one step so a reader never sees it half written."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=prefix, suffix=".tmp")
    try:
        # newline="\n" pins the line endings. Without it, Python's text mode
        # writes Windows line endings on Windows, so the same configuration file
        # would differ byte for byte between a desktop and a field station and
        # would show up as an entirely rewritten file in version control.
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, str(target))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _persist_settings(settings) -> list:
    """Write the configuration back to disk, machine-specific paths separated out.

    The configuration is validated before anything is written, so an invalid
    change is refused rather than saved. What is then written goes to two files.
    Every absolute path is a description of this one computer and carries the
    account name of whoever is running it, so those values go to the gitignored
    local file; the committed file keeps the value it already held. The split is
    decided by shape, not by a list of known fields, so a path field added later
    is covered without anyone remembering to cover it.

    The check before the write is deliberate rather than defensive. A leak of
    this kind is silent, reaches a public remote, and survives in the history
    after the file is cleaned, so a save that would reintroduce one is refused
    outright instead of trusted to the splitting logic being correct.

    A configuration that already holds a machine path is migrated rather than
    rejected. Refusing the save in that case blocked every unrelated edit, down
    to changing the colour theme, because the offending value was one the person
    had not touched. The live value is filed in the local override file and the
    committed file is cleaned wherever a clean value can stand in its place.
    Where the field is required and no published value exists to fall back to,
    the save still proceeds and reports what remains, since blocking the edit
    neither removes the path nor tells anyone it is there.

    Returns the warnings raised while splitting, so a caller can pass them on.
    """
    from audtheia.config import (
        _validate,
        ConfigError,
        collect_absolute_paths,
        pointer_value,
        _is_absolute_path_value,
        _contains_machine_path,
    )

    try:
        _validate(settings.raw)
    except ConfigError as exc:
        raise BackendError(f"refusing to save an invalid configuration: {exc}") from exc

    target = Path(settings.settings_path)

    # What the committed file holds today. Any path being moved out keeps the
    # value already published rather than being blanked, so a save made on a
    # machine with an external store does not strip the defaults every other
    # machine relies on.
    previous: dict = {}
    if target.exists():
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                previous = loaded
        except (OSError, json.JSONDecodeError):
            previous = {}

    overrides = collect_absolute_paths(settings.raw)

    tracked = copy.deepcopy(settings.raw)
    from audtheia.config import apply_local_overrides as _apply
    from audtheia.config import local_only_values

    # A model slot is this machine's deployment. Any member that differs from the
    # committed value is kept in the local file and the committed file keeps what
    # it already published, so switching a model never changes a tracked file. A
    # slot the committed file does not have yet, such as a station just added, is
    # saved normally.
    _missing = object()
    model_slot_stand_in = {}
    for pointer, value in local_only_values(settings.raw).items():
        published = pointer_value(previous, pointer, _missing)
        if published is _missing or published == value or pointer in overrides:
            continue
        overrides[pointer] = value
        model_slot_stand_in[pointer] = published
    _apply(tracked, model_slot_stand_in)

    warnings: list = []

    # What the committed file should hold in place of each machine path. The
    # value already published is the right stand-in, unless it is itself a
    # machine path, in which case there is nothing clean to fall back to and the
    # field is cleared so the path stops being published.
    stand_in = {}
    polluted = []
    for pointer in overrides:
        if pointer in model_slot_stand_in:
            continue
        prior = pointer_value(previous, pointer)
        if _is_absolute_path_value(prior) or _contains_machine_path(prior):
            stand_in[pointer] = None
            polluted.append(pointer)
        else:
            stand_in[pointer] = prior
    _apply(tracked, stand_in)

    # Clearing a required field would make the committed file unloadable, which
    # helps nobody. Where that happens the published value is put back and the
    # person is told which field still names their machine, so they can point it
    # somewhere shared or accept it knowingly.
    if polluted:
        try:
            _validate(tracked)
        except ConfigError:
            _apply(tracked, {p: pointer_value(previous, p) for p in polluted})
            listed = ", ".join(sorted(polluted))
            warnings.append(
                f"the saved configuration still names this machine at {listed}, "
                "because the field is required and has no shared value to fall "
                "back to. Point it at a location inside the repository, or move "
                "it to the local override file, before publishing this file."
            )

    introduced = sorted(set(collect_absolute_paths(tracked)) - set(polluted))
    if introduced:
        listed = ", ".join(introduced)
        raise BackendError(
            "refusing to save: absolute paths would be written to the committed "
            f"configuration ({listed}). An absolute path identifies one machine "
            "and must go to the local override file instead."
        )

    # A save that changes nothing in the committed configuration leaves the file
    # untouched, byte for byte, so switching a model, whose slot lives in the
    # local file, never rewrites or reformats a tracked file.
    if tracked != previous:
        _write_json_atomically(target, tracked, ".settings-")

    local_target = Path(settings.local_overrides_path)
    if overrides or local_target.exists():
        _write_json_atomically(
            local_target,
            {"_comment": _LOCAL_OVERRIDES_COMMENT, "overrides": overrides},
            ".settings-local-",
        )

    return warnings


# The credential keys a person may set from the interface. These are the
# species-data credentials only; the hotspot and SSH passwords belong to station
# provisioning and are never editable through this path.
SPECIES_SECRET_KEYS = ("iucn_api_key", "gbif_username", "gbif_password")


def _secrets_file_path(settings) -> Path:
    """The resolved path to the local, uncommitted secrets file."""
    ref = settings.raw.get("secrets", {}).get("path", "config/secrets.json")
    path = Path(ref)
    if not path.is_absolute():
        path = Path(settings.repo_root) / path
    return path


def _read_secrets_file(path: Path) -> dict:
    """Read the secrets file if present, returning an empty map otherwise."""
    if not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - a malformed file is treated as empty here
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _write_secrets_file(path: Path, secrets: dict) -> None:
    """Write the secrets file atomically, creating its directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".secrets-", suffix=".tmp")
    try:
        # newline="\n" pins the line endings. Without it, Python's text mode
        # writes Windows line endings on Windows, so the same configuration file
        # would differ byte for byte between a desktop and a field station and
        # would show up as an entirely rewritten file in version control.
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(secrets, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, str(path))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _species_secret_status(settings) -> dict:
    """Which species-data credentials are set, never their values."""
    secrets = getattr(settings, "secrets", {}) or {}
    return {key: bool(str(secrets.get(key) or "").strip()) for key in SPECIES_SECRET_KEYS}


# In-progress field-station provisioning runs, keyed by station id. Each entry
# holds the running process and the log file its output streams to, so the
# interface can poll a connection without blocking the request that started it.
_PROVISION_JOBS: dict = {}


# Running desktop capture sessions, keyed by station id. Each value is a
# LiveCapture handle whose stop brings down the monitor and scheduler threads it
# started, so the interface can start and stop capture without a terminal.
_CAPTURE_JOBS: dict = {}

# Running desktop ACOUSTIC capture sessions, keyed by station id, kept separate
# from the vision jobs so a station can run one, the other, or both at once.
_AUDIO_CAPTURE_JOBS: dict = {}

# Stations whose capture is being started: the source is still being opened, so
# there is no running job to report yet. Held so a second Start, for example
# from a panel reopened while the first was opening, is refused instead of
# racing it, and so the panel can show the station as starting.
_CAPTURE_STARTING: set = set()
_capture_lock = threading.Lock()
# Stations whose capture ended while the verification after an earlier capture
# was still running; that verification makes one more pass before it finishes.
_VERIFY_AGAIN: set = set()
# Stations whose audio source is being opened. A web address is downloaded in
# full before listening starts, which can take minutes for a long recording, so
# the source is opened in the background and the panel shows the station as
# starting; a failure to open it is kept here for the panel to show.
_AUDIO_STARTING: set = set()
_AUDIO_START_ERRORS: dict = {}


def _new_station_dict(station_id: str, name: str, environment: str, habitat: Optional[str]) -> dict:
    """A complete, valid station configuration with sensible defaults.

    The identifier is generated, the device sensors default to on, and the
    channel list starts empty (environmental sensors are added from the Sensors
    settings). Every model slot is present but unset. A station's models are the
    one thing this cannot guess: the field screener and the desktop verifier are
    trained on the species the person deployed the station to watch, so naming a
    file here would assert a model that does not exist and, worse, would name an
    architecture the model may not be. The station validates with the slots null
    and reports itself honestly as having no model set until it is pointed at
    real files under Settings, Model paths.
    """
    station = {
        "station_id": station_id,
        "station_name": name,
        "environment_type": environment,
        "target_species": [],
        "location": {"latitude": None, "longitude": None, "elevation": None},
        "sensors": {"camera": {"enabled": True}, "audio": {"enabled": True}, "gps": {"enabled": True}},
        "channels": [],
        "models": {
            "visual_pi": {"path": None, "version": None, "citation": None},
            "visual_desktop": {"path": None, "version": None, "citation": None},
            "acoustic": {
                "path": None,
                "labels_path": None,
                "sample_rate": None,
                "window_seconds": None,
                "output_key": None,
                "version": None,
                "citation": None,
            },
        },
        "capture": {
            "fps": 10,
            "resolution": {"width": 1280, "height": 720},
            "bytetrack": {"track_activation_threshold": 0.25, "minimum_matching_threshold": 0.8, "track_close_frames": 20, "frame_rate": 10},
            "representative_frame_rule": "highest_confidence",
            "max_event_duration_seconds": 300,
            "audio": {"pre_roll_seconds": 3.0, "post_roll_seconds": 3.0, "max_clip_seconds": 30.0},
            "acoustic": {"onset_threshold": 0.5, "silence_close_seconds": 3.0},
            "soundscape": {"enabled": False, "metrics": [], "cadence_seconds": 60},
        },
    }
    if habitat:
        station["habitat"] = habitat
    return station


# ===========================================================================
# The guarded settings write path
#
# Editing configuration from the interface is deliberately narrow. Only the
# fields listed in the allowlist below can be changed, so a system-owned value
# such as a station's identifier or a derived path is never reachable from a
# request; a field that is not listed is simply refused. Each listed field
# carries a small validator, and after every change in a batch is applied to a
# working copy the whole configuration is validated once more and written
# atomically through the same path the rest of the backend uses. A rejected
# change leaves the saved file exactly as it was.
# ===========================================================================


def _v_bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise SettingsUpdateError(f"{where} must be true or false")
    return value


def _v_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SettingsUpdateError(f"{where} must be a number")
    return value


def _v_positive_number(value: Any, where: str) -> float:
    number = _v_number(value, where)
    if number <= 0:
        raise SettingsUpdateError(f"{where} must be greater than zero")
    return number


def _v_nonnegative_number(value: Any, where: str) -> float:
    number = _v_number(value, where)
    if number < 0:
        raise SettingsUpdateError(f"{where} must be zero or greater")
    return number


def _v_unit_interval(value: Any, where: str) -> float:
    number = _v_number(value, where)
    if not (0 <= number <= 1):
        raise SettingsUpdateError(f"{where} must be between 0 and 1")
    return number


def _v_positive_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SettingsUpdateError(f"{where} must be a whole number of one or more")
    return value


def _v_nonnegative_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SettingsUpdateError(f"{where} must be a whole number of zero or more")
    return value


def _v_int_range(low: int, high: int):
    def _inner(value: Any, where: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not (low <= value <= high):
            raise SettingsUpdateError(f"{where} must be a whole number between {low} and {high}")
        return value
    return _inner


def _v_nonempty_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SettingsUpdateError(f"{where} must be a non-empty text value")
    return value.strip()


def _v_str_or_null(value: Any, where: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise SettingsUpdateError(f"{where} must be text, or empty to clear it")
    trimmed = value.strip()
    return trimmed or None


def _v_path_or_null(value: Any, where: str) -> Optional[str]:
    """A model path, or null to state plainly that no model is set.

    Clearing a model path has to be possible, because the alternative is a
    configuration that always names a file whether or not one exists. The key
    itself must stay: the configuration validator requires the key to be
    present, and only its value may be null, so this returns None rather than
    signalling a deletion. Backslashes are normalised so a path pasted from a
    Windows file dialog resolves the same way on the field station.

    A matched pair of surrounding quotes is removed first. Windows "Copy as
    path" wraps the path in double quotes and people paste exactly that, which
    is the normal way to get a long path into the field. Kept as written, the
    quotes become part of the name, no file is ever found at it, and the
    interface reports a model as missing while pointing at a path that looks
    correct on screen. Capture sources have always accepted the quoted form, so
    a model path accepting it too is consistency rather than a new allowance.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise SettingsUpdateError(f"{where} must be a file path, or empty to clear it")
    trimmed = value.strip()
    if len(trimmed) >= 2 and trimmed[0] == trimmed[-1] and trimmed[0] in ("'", '"'):
        trimmed = trimmed[1:-1].strip()
    trimmed = trimmed.replace("\\", "/")
    return trimmed or None


def _v_desktop_verifier(value: Any, where: str):
    """Which desktop model verifies a station's frames, or null for the default."""
    if value in (None, ""):
        return None
    if value not in ("visual_rfdetr", "visual_bioclip"):
        raise SettingsUpdateError(f"{where} must be visual_rfdetr, visual_bioclip, or empty")
    return value


def _v_choice(choices):
    def _inner(value: Any, where: str):
        if value not in choices:
            raise SettingsUpdateError(f"{where} must be one of: {', '.join(choices)}")
        return value
    return _inner


def _v_number_in_range(low: float, high: float, unit: str):
    """A number within an inclusive range, or null to clear the value.

    Used for a station's fixed coordinates: a person can enter a position or
    clear it, and a value outside its valid degree range is refused here with a
    clear reason rather than reaching the record.
    """
    def _inner(value: Any, where: str) -> Optional[float]:
        if value is None:
            return None
        number = _v_number(value, where)
        if not (low <= number <= high):
            raise SettingsUpdateError(f"{where} must be between {low} and {high} {unit}, or empty to clear it")
        return number
    return _inner


def _v_number_or_null(value: Any, where: str) -> Optional[float]:
    """Any number, or null to clear the value."""
    if value is None:
        return None
    return _v_number(value, where)


def _v_positive_number_or_null(value: Any, where: str) -> Optional[float]:
    """A number greater than zero, or null to clear the value.

    Used for an acoustic model's window length, which a person may enter or
    leave unset for the model file's own shape to supply.
    """
    if value is None:
        return None
    return _v_positive_number(value, where)


def _v_positive_int_or_null(value: Any, where: str) -> Optional[int]:
    """A whole number greater than zero, or null to clear the value.

    Used for an acoustic model's sample rate, which is not stored in the model
    file and so is entered or confirmed once rather than read.
    """
    if value is None:
        return None
    return _v_positive_int(value, where)


def _v_report_formats(value: Any, where: str) -> list:
    from audtheia.config import REPORT_FORMATS

    if not isinstance(value, list) or not value:
        raise SettingsUpdateError(f"{where} must list at least one format")
    out: list = []
    for fmt in value:
        if fmt not in REPORT_FORMATS:
            raise SettingsUpdateError(f"{where} entries must be one of: {', '.join(REPORT_FORMATS)}")
        if fmt not in out:
            out.append(fmt)
    return out


def _v_timezone(value: Any, where: str) -> str:
    """Accept only a time zone the host can actually resolve, or 'auto'.

    This mirrors what the runtime does when it localizes a timestamp, so a value
    that saves here is a value the interface can display with, rather than one
    that validates as text but fails the first time it is used.
    """
    if not isinstance(value, str) or not value.strip():
        raise SettingsUpdateError(f"{where} must be a time zone name or 'auto'")
    name = value.strip()
    if name == "auto":
        return name
    try:
        from zoneinfo import ZoneInfo

        ZoneInfo(name)
    except Exception as exc:  # noqa: BLE001 - reported as a clear client error
        raise SettingsUpdateError(
            f"{where} {name!r} is not a resolvable time zone; use 'auto' or a name "
            f"like 'America/Puerto_Rico'"
        ) from None
    return name


def _editable_field_specs() -> dict:
    """The allowlist of user-editable fields, grouped by scope.

    Each entry maps a stable field key the interface sends to the location of the
    value and the validator that guards it. Anything absent from this map cannot
    be changed through the interface.
    """
    from audtheia.config import (
        REPORT_SCHEDULES,
        DREAM_SCHEDULES,
        ANALYSIS_LOCATIONS,
        BASELINE_PERIOD_GRANULARITIES,
    )

    return {
        "global": {
            "reports_schedule": {"path": ["schedules", "reports", "schedule"], "validate": _v_choice(REPORT_SCHEDULES)},
            "reports_formats": {"path": ["schedules", "reports", "formats"], "validate": _v_report_formats},
            "dream_schedule": {"path": ["schedules", "dream_pass", "schedule"], "validate": _v_choice(DREAM_SCHEDULES)},
            "local_timezone": {"path": ["localization", "local_timezone"], "validate": _v_timezone},
            "ui_theme": {"path": ["ui", "theme"], "validate": _v_str_or_null},
            "ui_last_dark": {"path": ["ui", "last_dark"], "validate": _v_str_or_null},
            "ui_last_light": {"path": ["ui", "last_light"], "validate": _v_str_or_null},
            "visual_rfdetr_path": {"path": ["desktop_models", "visual_rfdetr", "path"], "validate": _v_path_or_null, "is_path": True},
            "visual_rfdetr_version": {"path": ["desktop_models", "visual_rfdetr", "version"], "validate": _v_str_or_null},
            "visual_rfdetr_citation": {"path": ["desktop_models", "visual_rfdetr", "citation"], "validate": _v_str_or_null},
            "acoustic_perch_path": {"path": ["desktop_models", "acoustic_perch", "path"], "validate": _v_path_or_null, "is_path": True},
            "acoustic_perch_labels_path": {"path": ["desktop_models", "acoustic_perch", "labels_path"], "validate": _v_path_or_null, "is_path": True},
            "acoustic_perch_version": {"path": ["desktop_models", "acoustic_perch", "version"], "validate": _v_str_or_null},
            "acoustic_perch_citation": {"path": ["desktop_models", "acoustic_perch", "citation"], "validate": _v_str_or_null},
            "visual_bioclip_version": {"path": ["desktop_models", "visual_bioclip", "version"], "validate": _v_str_or_null},
            "visual_bioclip_citation": {"path": ["desktop_models", "visual_bioclip", "citation"], "validate": _v_str_or_null},
            "analysis_location": {"path": ["analysis", "per_observation_analysis_location"], "validate": _v_choice(ANALYSIS_LOCATIONS)},
            "baseline_period_granularity": {"path": ["analysis", "baseline", "period_granularity"], "validate": _v_choice(BASELINE_PERIOD_GRANULARITIES)},
            "salience_weight_confidence": {"path": ["analysis", "salience", "weights", "confidence"], "validate": _v_nonnegative_number},
            "salience_weight_anomaly": {"path": ["analysis", "salience", "weights", "anomaly"], "validate": _v_nonnegative_number},
            "salience_weight_rarity": {"path": ["analysis", "salience", "weights", "rarity"], "validate": _v_nonnegative_number},
            "salience_min_effective_n": {"path": ["analysis", "salience", "anomaly", "min_effective_n"], "validate": _v_nonnegative_int},
            "field_qc_pass_confidence": {"path": ["analysis", "thresholds", "field_qc", "pass_confidence"], "validate": _v_unit_interval},
            "verification_clear_confidence": {"path": ["analysis", "thresholds", "verification", "clear_confidence"], "validate": _v_unit_interval},
            "verification_max_frames_scored": {"path": ["analysis", "thresholds", "verification", "max_frames_scored"], "validate": _v_positive_number},
            "dream_min_periods_for_trend": {"path": ["analysis", "thresholds", "dream", "min_periods_for_trend"], "validate": _v_positive_number},
            "dream_min_events_for_correlation": {"path": ["analysis", "thresholds", "dream", "min_events_for_correlation"], "validate": _v_positive_number},
            "dream_min_events_for_co_occurrence": {"path": ["analysis", "thresholds", "dream", "min_events_for_co_occurrence"], "validate": _v_positive_number},
            "dream_min_abs_effect": {"path": ["analysis", "thresholds", "dream", "min_abs_effect"], "validate": _v_nonnegative_number},
            "dream_max_p_value": {"path": ["analysis", "thresholds", "dream", "max_p_value"], "validate": _v_unit_interval},
            "media_image_format": {"path": ["media", "image", "format"], "validate": _v_nonempty_str},
            "media_image_quality": {"path": ["media", "image", "quality"], "validate": _v_int_range(1, 100)},
            "media_audio_format": {"path": ["media", "audio", "format"], "validate": _v_nonempty_str},
            "media_audio_sample_width_bytes": {"path": ["media", "audio", "sample_width_bytes"], "validate": _v_positive_int},
            "buffer_high_water_pct": {"path": ["buffer", "high_water_pct"], "validate": _v_positive_number},
            "buffer_hard_ceiling_pct": {"path": ["buffer", "hard_ceiling_pct"], "validate": _v_positive_number},
            "buffer_auto_sync_when_reachable": {"path": ["buffer", "auto_sync_when_reachable"], "validate": _v_bool},
            "buffer_pause_capture_at_ceiling": {"path": ["buffer", "pause_capture_at_ceiling"], "validate": _v_bool},
        },
        "station": {
            "station_name": {"path": ["station_name"], "validate": _v_nonempty_str},
            "capture_source_video": {"path": ["capture", "source", "video"], "validate": _v_str_or_null},
            "capture_source_audio": {"path": ["capture", "source", "audio"], "validate": _v_str_or_null},
            "sensor_camera_enabled": {"path": ["sensors", "camera", "enabled"], "validate": _v_bool},
            "sensor_audio_enabled": {"path": ["sensors", "audio", "enabled"], "validate": _v_bool},
            "sensor_gps_enabled": {"path": ["sensors", "gps", "enabled"], "validate": _v_bool},
            "station_latitude": {"path": ["location", "latitude"], "validate": _v_number_in_range(-90, 90, "degrees")},
            "station_longitude": {"path": ["location", "longitude"], "validate": _v_number_in_range(-180, 180, "degrees")},
            "station_elevation": {"path": ["location", "elevation"], "validate": _v_number_or_null},
            "visual_pi_path": {"path": ["models", "visual_pi", "path"], "validate": _v_path_or_null, "is_path": True},
            "visual_pi_version": {"path": ["models", "visual_pi", "version"], "validate": _v_str_or_null},
            "visual_pi_citation": {"path": ["models", "visual_pi", "citation"], "validate": _v_str_or_null},
            "visual_desktop_path": {"path": ["models", "visual_desktop", "path"], "validate": _v_path_or_null, "is_path": True},
            "desktop_verifier": {"path": ["models", "desktop_verifier"], "validate": _v_desktop_verifier},
            "visual_desktop_version": {"path": ["models", "visual_desktop", "version"], "validate": _v_str_or_null},
            "visual_desktop_citation": {"path": ["models", "visual_desktop", "citation"], "validate": _v_str_or_null},
            # The acoustic model is one flat block: a station listens with one
            # model in one place. The path and labels file are set here, along
            # with the audio shape the file expects (sample rate, window length,
            # output key) and the version and citation. No model family is named.
            "acoustic_path": {"path": ["models", "acoustic", "path"], "validate": _v_path_or_null, "is_path": True},
            "acoustic_labels_path": {"path": ["models", "acoustic", "labels_path"], "validate": _v_path_or_null, "is_path": True},
            "acoustic_sample_rate": {"path": ["models", "acoustic", "sample_rate"], "validate": _v_positive_int_or_null},
            "acoustic_window_seconds": {"path": ["models", "acoustic", "window_seconds"], "validate": _v_positive_number_or_null},
            "acoustic_output_key": {"path": ["models", "acoustic", "output_key"], "validate": _v_str_or_null},
            "acoustic_version": {"path": ["models", "acoustic", "version"], "validate": _v_str_or_null},
            "acoustic_citation": {"path": ["models", "acoustic", "citation"], "validate": _v_str_or_null},
            "capture_fps": {"path": ["capture", "fps"], "validate": _v_positive_number},
            "resolution_width": {"path": ["capture", "resolution", "width"], "validate": _v_positive_number},
            "resolution_height": {"path": ["capture", "resolution", "height"], "validate": _v_positive_number},
            "bytetrack_track_activation_threshold": {"path": ["capture", "bytetrack", "track_activation_threshold"], "validate": _v_positive_number},
            "bytetrack_minimum_matching_threshold": {"path": ["capture", "bytetrack", "minimum_matching_threshold"], "validate": _v_positive_number},
            "bytetrack_track_close_frames": {"path": ["capture", "bytetrack", "track_close_frames"], "validate": _v_positive_number},
            "bytetrack_frame_rate": {"path": ["capture", "bytetrack", "frame_rate"], "validate": _v_positive_number},
            "max_event_duration_seconds": {"path": ["capture", "max_event_duration_seconds"], "validate": _v_positive_number},
        },
        "channel": {
            "enabled": {"path": ["enabled"], "validate": _v_bool},
            "unit": {"path": ["unit"], "validate": _v_nonempty_str},
            "marine": {"path": ["marine"], "validate": _v_bool},
            "driver_interface": {"path": ["driver", "interface"], "validate": _v_nonempty_str},
            "driver_address": {"path": ["driver", "address"], "validate": _v_str_or_null},
            "driver_type": {"path": ["driver", "type"], "validate": _v_nonempty_str},
            "qc_gross_min": {"path": ["qc", "gross_range", "min"], "validate": _v_number},
            "qc_gross_max": {"path": ["qc", "gross_range", "max"], "validate": _v_number},
            "qc_sensor_min": {"path": ["qc", "sensor_range", "min"], "validate": _v_number},
            "qc_sensor_max": {"path": ["qc", "sensor_range", "max"], "validate": _v_number},
        },
    }


def _set_nested(target: dict, segments: list, value: Any) -> None:
    """Set value at a nested key path, creating intermediate objects as needed."""
    cursor = target
    for segment in segments[:-1]:
        nxt = cursor.get(segment)
        if not isinstance(nxt, dict):
            nxt = {}
            cursor[segment] = nxt
        cursor = nxt
    cursor[segments[-1]] = value


def _same_model_file(left: Any, right: Any, repo_root) -> bool:
    """Whether two configured paths name the same file on this machine.

    Compared after resolution rather than as text, so a relative path and an
    absolute one that reach the same file are recognised as the same model. A
    path that cannot be resolved falls back to a normalised text comparison.
    """
    if not isinstance(left, str) or not isinstance(right, str):
        return False

    def _resolve(value: str):
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = Path(repo_root) / candidate
        try:
            return candidate.resolve()
        except OSError:
            return None

    a, b = _resolve(left), _resolve(right)
    if a is not None and b is not None:
        return a == b
    return left.strip().replace("\\", "/") == right.strip().replace("\\", "/")


def _find_station_in(draft: dict, station_id: Any) -> dict:
    if not station_id or not isinstance(station_id, str):
        raise SettingsUpdateError("a station_id is required for this change")
    for station in draft.get("stations", []):
        if station.get("station_id") == station_id:
            return station
    raise SettingsUpdateError(f"no station with id {station_id}")


def _find_channel_in(station: dict, channel_id: Any) -> dict:
    if not channel_id or not isinstance(channel_id, str):
        raise SettingsUpdateError("a channel_id is required for this change")
    for channel in station.get("channels", []):
        if channel.get("id") == channel_id:
            return channel
    raise SettingsUpdateError(f"no channel with id {channel_id}")


def _apply_setting_change(draft: dict, change: Any, specs: dict, warnings: list, repo_root) -> None:
    """Validate one change and apply it to the working configuration copy."""
    if not isinstance(change, dict):
        raise SettingsUpdateError("each change must be an object")
    scope = change.get("scope")
    field = change.get("field")
    scope_specs = specs.get(scope)
    if scope_specs is None:
        raise SettingsUpdateError(f"unknown change scope {scope!r}")
    spec = scope_specs.get(field)
    if spec is None:
        raise SettingsUpdateError(f"{field!r} is not an editable field")

    where = f"{scope}.{field}"
    value = spec["validate"](change.get("value"), where)

    if scope == "global":
        target = draft
    elif scope == "station":
        target = _find_station_in(draft, change.get("station_id"))
    else:
        station = _find_station_in(draft, change.get("station_id"))
        target = _find_channel_in(station, change.get("channel_id"))

    _set_nested(target, spec["path"], value)

    # A model path that names a file not yet present is allowed and noted, not
    # refused, so a person can point at a model they are about to add. Clearing a
    # path to null is a deliberate statement that no model is set and needs no
    # warning at all.
    if spec.get("is_path") and isinstance(value, str):
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = Path(repo_root) / candidate
        if not candidate.exists():
            warnings.append(f"{where}: no file is present yet at {value}")

        # A slot takes one kind of file, and the kinds are not interchangeable:
        # an acoustic model in a visual screening slot reports itself present
        # and then fails at capture, while the acoustic slot it belonged in
        # still reads as empty. The shape is knowable from the filename, so it
        # is said here rather than left to be discovered during a run.
        expected = _EXPECTED_MODEL_SUFFIXES.get(field)
        suffix = candidate.suffix.lower()
        if expected and suffix and suffix not in expected:
            warnings.append(
                f"{where}: this slot expects {' or '.join(sorted(expected))} and "
                f"the file given ends in {suffix}. {_SLOT_PURPOSE.get(field, '')} "
                f"Check the file is in the slot you meant."
            )

        # A classifier reports a class number, and the labels file is what turns
        # that number into a name. Without one the model runs perfectly well and
        # every detection is recorded as a bare index, which reads like a
        # species identifier and is not one. Said at the moment the model is
        # set, because that is the moment the labels file is to hand. The
        # acoustic slot never enforces a file type: the model may be TFLite, a
        # SavedModel, ONNX, or another form, so only the missing-labels case and
        # a label-count mismatch are reported, never a suffix.
        if field == "acoustic_path":
            station = _find_station_in(draft, change.get("station_id")) or {}
            acoustic = ((station.get("models") or {}).get("acoustic")) or {}
            labels_value = acoustic.get("labels_path")
            if not labels_value:
                warnings.append(
                    f"{where}: no labels file is set for this model, so detections "
                    f"will be recorded by class number instead of a name. Set the "
                    f"acoustic labels file as well."
                )
            else:
                warnings.extend(_acoustic_label_count_warnings(where, candidate, labels_value, repo_root))

    # Verification by the same weights is not verification. A desktop screening
    # model that is the same file as the hub verifier means an event is scored
    # and then re-scored by one model, so the agreement recorded against it
    # carries no independent evidence. Allowed, because a person may deliberately
    # run one model while trialling, but never allowed to happen silently.
    if spec.get("is_path") and field == "visual_desktop_path" and isinstance(value, str):
        verifier = ((draft.get("desktop_models") or {}).get("visual_rfdetr") or {}).get("path")
        if verifier and _same_model_file(value, verifier, repo_root):
            warnings.append(
                f"{where}: this is the same file as the desktop verification model. "
                f"Screening and verification would run identical weights, so the "
                f"agreement figures recorded for this station would not be "
                f"independent evidence."
            )


# What kind of file each visual slot takes. These two are fixed by the runtime
# that loads them, not by what is being studied: a Hailo accelerator reads a
# compiled .hef and nothing else, and the desktop reads ONNX through ONNX
# Runtime. So a mismatch here is always an error worth reporting.
#
# The acoustic slots are deliberately absent. An acoustic model may be TFLite,
# a TensorFlow SavedModel, ONNX, or another form entirely, depending on what
# the person trained and on what they are listening to. Whoever is recording
# cetaceans, bats, or reef fish will not be carrying the same file type as
# whoever is recording birds, and the application must not assume otherwise.
_EXPECTED_MODEL_SUFFIXES = {
    "visual_pi_path": {".hef"},
    "visual_desktop_path": {".onnx"},
    "visual_rfdetr_path": {".onnx"},
    "acoustic_perch_path": {".onnx"},
}

# Said alongside a mismatch so the message names what the slot is for, rather
# than only reporting that the file chosen is wrong.
_SLOT_PURPOSE = {
    "visual_pi_path": "This slot is the station's own screening model, compiled for its accelerator.",
    "visual_desktop_path": "This slot screens video frames during desktop capture. A model that listens to audio belongs in the acoustic slot.",
    "visual_rfdetr_path": "This slot re-scores saved video frames on this computer.",
    "acoustic_perch_path": "This slot checks pure sound events on this computer with a second sound model.",
}

def _station_deployment(station: dict) -> dict:
    """Where a station runs, read from its configuration rather than assumed.

    A station is a field deployment when it carries a screening model compiled
    for its accelerator (models.visual_pi.path, a .hef that cannot exist without
    the field hardware). It runs on the desktop when it carries a desktop
    screening model (models.visual_desktop.path) or a desktop capture source
    (capture.source.video or capture.source.audio). A station may be both, and
    one that is neither is simply unconfigured and is reported as such rather
    than being filed under either. This is what a station is classified by, so a
    station created on this computer is not assumed to be out in a field.
    """
    models = station.get("models") or {}
    source = (station.get("capture") or {}).get("source") or {}
    field = bool((models.get("visual_pi") or {}).get("path"))
    desktop = (
        bool((models.get("visual_desktop") or {}).get("path"))
        or bool(source.get("video"))
        or bool(source.get("audio"))
    )
    return {"field": field, "desktop": desktop, "configured": field or desktop}


def _normalise_entered_path(text: str) -> str:
    """Strip one matched quote pair and normalise separators, as the save path does.

    Windows "Copy as path" wraps a path in double quotes and uses backslashes;
    pasted verbatim, the quotes would become part of the name and no file would
    be found. This applies the same healing the guarded save applies, so a probe
    at entry resolves the same file the save eventually will.
    """
    trimmed = str(text).strip()
    if len(trimmed) >= 2 and trimmed[0] == trimmed[-1] and trimmed[0] in ("'", '"'):
        trimmed = trimmed[1:-1].strip()
    return trimmed.replace("\\", "/")


def _load_acoustic_shape_proposals(settings) -> dict:
    """The sample-rate proposal table, keyed by measured model fingerprint.

    Lives in config/model_sources.json as data, not code, so no model family is
    named in any configuration key or validation rule. Read only to offer a
    proposed sample rate for a recognised fingerprint; a missing or unreadable
    file simply yields no proposal, and the rate is then entered by hand.
    """
    try:
        path = Path(settings.repo_root) / "config" / "model_sources.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        block = data.get("acoustic_shape_proposals", {})
        by_fingerprint = block.get("by_fingerprint", {})
        return by_fingerprint if isinstance(by_fingerprint, dict) else {}
    except (OSError, json.JSONDecodeError, AttributeError):
        return {}


def _count_label_lines(labels_path: Path) -> Optional[int]:
    """How many class names a labels file holds, or None if it cannot be read.

    A `.json` file may hold a list of names or an index-to-name map; any other
    file is one name per line, blank lines and comment lines ignored. A file that
    cannot be read yields None so the caller simply skips the count check.
    """
    try:
        text = labels_path.read_text(encoding="utf-8")
    except OSError:
        return None
    if labels_path.suffix.lower() == ".json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, (list, tuple)):
            return len(parsed)
        if isinstance(parsed, dict):
            return len(parsed)
        return None
    return len([ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")])


def _acoustic_label_count_warnings(where: str, model_candidate: Path, labels_value: str, repo_root) -> list:
    """Warn when a labels file's line count disagrees with the model's class head.

    A labels file with one fewer or one more line than the model has classes is
    a silent off-by-one that a presence check cannot catch: every detection is
    then named by the wrong neighbour. The class-head width is read from the
    model file when it is a probeable `.tflite`; when it is not, or either file
    is absent, no count is possible and nothing is warned, since a missing file
    is already reported elsewhere. No file type is required of the model here.
    """
    warnings: list = []
    labels_candidate = Path(labels_value)
    if not labels_candidate.is_absolute():
        labels_candidate = Path(repo_root) / labels_candidate
    if not labels_candidate.exists() or not model_candidate.exists():
        return warnings
    if model_candidate.suffix.lower() != ".tflite":
        return warnings
    try:
        from audtheia.pipeline.acoustic import probe_acoustic_model
        probed = probe_acoustic_model(model_candidate)
        class_count = probed.get("read", {}).get("class_count")
    except Exception:  # noqa: BLE001 - a model that cannot be probed just skips the check
        class_count = None
    label_count = _count_label_lines(labels_candidate)
    if class_count and label_count and class_count != label_count:
        warnings.append(
            f"{where}: this labels file has {label_count} names but the model has "
            f"{class_count} classes. A mismatch means detections are named by the "
            f"wrong class. Check the labels file matches the model."
        )
    return warnings


# How many recent observations to scan when finding each channel's most recent
# reading for the sensors overview. Readings are captured at detection events, so
# a few hundred recent observations covers the latest value per channel without a
# new storage query.
_READING_SCAN_LIMIT = 300


def _commit_draft(settings, draft: dict) -> None:
    """Swap a validated working copy in as the live configuration, or roll back.

    The draft becomes the live configuration only if it passes the full validator
    and writes; any failure restores the previous configuration untouched.
    """
    original = settings.raw
    settings.raw = draft
    try:
        _persist_settings(settings)
    except BackendError:
        settings.raw = original
        raise


def _clean_channel_request(request) -> dict:
    """Validate and shape a new environmental channel from a request.

    A channel is an environmental sensor a station records: an identifier, a unit,
    whether it is a marine channel (which carries an oceanographic quality flag),
    whether it is enabled, its hardware driver, and optional quality-control bounds.
    The shape mirrors the channels already in the configuration so a new one reads
    and validates exactly like the reference ones.
    """
    channel_id = request.id
    if not isinstance(channel_id, str) or not channel_id.strip():
        raise SettingsUpdateError("a channel id is required")

    channel: dict = {
        "id": channel_id.strip(),
        "unit": _v_nonempty_str(request.unit, "channel.unit"),
        "marine": request.marine if isinstance(request.marine, bool) else False,
        "enabled": request.enabled if isinstance(request.enabled, bool) else True,
    }

    driver = request.driver
    if driver is not None:
        if not isinstance(driver, dict):
            raise SettingsUpdateError("channel.driver must be an object")
        cleaned_driver: dict = {}
        for key in ("interface", "address", "type"):
            if driver.get(key) not in (None, ""):
                cleaned_driver[key] = str(driver[key])
        if cleaned_driver:
            channel["driver"] = cleaned_driver

    qc = request.qc
    if qc is not None:
        if not isinstance(qc, dict):
            raise SettingsUpdateError("channel.qc must be an object")
        cleaned_qc: dict = {}
        for range_key in ("gross_range", "sensor_range"):
            rng = qc.get(range_key)
            if isinstance(rng, dict):
                bounds: dict = {}
                for bound in ("min", "max"):
                    if rng.get(bound) is not None:
                        bounds[bound] = _v_number(rng[bound], f"channel.qc.{range_key}.{bound}")
                if bounds:
                    cleaned_qc[range_key] = bounds
        if qc.get("detection_limit") is not None:
            cleaned_qc["detection_limit"] = _v_number(qc["detection_limit"], "channel.qc.detection_limit")
        if cleaned_qc:
            channel["qc"] = cleaned_qc

    return channel


def _latest_channel_readings(db, station_id) -> dict:
    """The most recent stored reading for each channel of one station.

    Built from the existing readers rather than a new query: it scans recent
    observations and keeps the newest reading seen per channel. A station with no
    captured readings yet returns an empty map, which the interface shows as a
    channel that is configured but has not reported.
    """
    latest: dict = {}
    try:
        observations = db.list_observations(station_id=station_id, limit=_READING_SCAN_LIMIT)
    except Exception:  # noqa: BLE001 - an unreadable record must not break the overview
        return latest
    for obs in observations:
        for reading in db.list_environmental_readings(obs["id"]):
            channel = reading.get("channel")
            if channel is None:
                continue
            stamp = reading.get("created_at") or ""
            current = latest.get(channel)
            if current is None or stamp > (current.get("created_at") or ""):
                latest[channel] = {
                    "value": reading.get("value"),
                    "unit": reading.get("unit"),
                    "status": reading.get("status"),
                    "qartod_flag": reading.get("qartod_flag"),
                    "created_at": reading.get("created_at"),
                }
    return latest


_DIR_SIZE_CACHE: dict = {}
_DIR_SIZE_TTL_SECONDS = 60.0


def _dir_size(path: Path) -> Optional[int]:
    """Total size in bytes of every file under a directory, or None if unreadable.

    A missing directory reports zero, which is the honest figure before any data
    has been captured. The walk reads each folder once with os.scandir, whose
    entries already carry their sizes on Windows, instead of asking the disk
    about every file separately; a data folder of tens of thousands of saved
    frames on an external drive took minutes the old way. A result is reused
    for a minute, so reopening the storage panel does not walk the drive again.
    """
    import os
    import time

    key = str(path)
    now = time.monotonic()
    if not path.exists():
        _DIR_SIZE_CACHE[key] = (now, 0)
        return 0
    cached = _DIR_SIZE_CACHE.get(key)
    if cached is not None and now - cached[0] < _DIR_SIZE_TTL_SECONDS:
        return cached[1]
    total = 0
    stack = [key]
    try:
        while stack:
            folder = stack.pop()
            try:
                with os.scandir(folder) as entries:
                    for entry in entries:
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                stack.append(entry.path)
                            elif entry.is_file(follow_symlinks=False):
                                total += entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            continue
            except OSError:
                continue
    except Exception:  # noqa: BLE001 - an unreadable tree reports unknown, not an error
        return None
    _DIR_SIZE_CACHE[key] = (now, total)
    return total


_DIR_SIZE_RUNNING: set = set()
_dir_size_lock = threading.Lock()


def _dir_size_in_background(path: Path) -> tuple:
    """(size, measuring): a folder's size without making the caller wait for it.

    A fresh measurement is returned at once. Otherwise the folder is measured in
    a background thread and the last known size, or None before the first
    measurement, is returned with measuring True, so a page asking for storage
    figures never waits on a walk of a large data folder.
    """
    import time

    key = str(path)
    cached = _DIR_SIZE_CACHE.get(key)
    if cached is not None and time.monotonic() - cached[0] < _DIR_SIZE_TTL_SECONDS:
        return cached[1], False
    with _dir_size_lock:
        if key not in _DIR_SIZE_RUNNING:
            _DIR_SIZE_RUNNING.add(key)

            def _measure() -> None:
                try:
                    _dir_size(path)
                finally:
                    with _dir_size_lock:
                        _DIR_SIZE_RUNNING.discard(key)

            threading.Thread(target=_measure, name="audtheia-dir-size", daemon=True).start()
    return (cached[1] if cached is not None else None), True


def _list_report_bundles(reports_dir: Path) -> list:
    """List report bundles already on disk, newest first."""
    if not reports_dir.exists():
        return []
    bundles = []
    for entry in sorted(reports_dir.iterdir(), reverse=True):
        if not entry.is_dir():
            continue
        # Paths are listed relative to the bundle, not the reports directory, so
        # a link is built as bundle + "/" + file without doubling the bundle name.
        # The chart images under assets/ are embedded in the PDF, so they are not
        # offered as separate downloads; the PDF and the CSV data are the
        # deliverables a person opens.
        files = []
        for p in sorted(entry.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(entry)
            if rel.parts and rel.parts[0] == "assets":
                continue
            files.append(str(rel).replace("\\", "/"))
        bundles.append({
            "name": entry.name,
            "modified_utc": datetime.fromtimestamp(entry.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "files": files,
        })
    return bundles


# ===========================================================================
# Application factory
# ===========================================================================


def create_app(settings, database):
    """Build the FastAPI application bound to one settings object and database.

    The web framework is imported here rather than at module load, so importing
    this module never requires it; only building the app does. A clear error is
    raised if the framework is absent.
    """
    try:
        from fastapi import Body, FastAPI, HTTPException, BackgroundTasks, Query
        from fastapi.responses import FileResponse
        from fastapi.staticfiles import StaticFiles
        from pydantic import BaseModel
    except ImportError as exc:  # pragma: no cover - exercised only without the framework
        raise BackendDependencyError(
            "The web backend needs the fastapi and uvicorn packages, which are "
            "not installed. Install them with: pip install fastapi uvicorn"
        ) from exc

    app = FastAPI(
        title="Audtheia",
        description="Local desktop backend for the Audtheia environmental record.",
        version="2",
        docs_url=f"{API_PREFIX}/docs",
        openapi_url=f"{API_PREFIX}/openapi.json",
    )

    db = database

    class DataDirectoryRequest(BaseModel):
        path: Optional[str] = None

    class ArchiveRequest(BaseModel):
        start: Optional[str] = None
        end: Optional[str] = None
        station_id: Optional[str] = None
        target_dir: Optional[str] = None
        reclaim: Optional[bool] = False

    class ReportRequest(BaseModel):
        station_id: Optional[str] = None
        start: Optional[str] = None
        end: Optional[str] = None
        formats: Optional[list] = None

    class SkillRequest(BaseModel):
        title: Optional[str] = None
        trigger_condition: Optional[str] = None
        instruction: Optional[str] = None
        tier: Optional[str] = None
        # The checkable condition a field skill runs on, as {source, field, op, value}.
        condition: Optional[dict] = None

    class LlmSelectRequest(BaseModel):
        name: Optional[str] = None

    class RetrainingExportRequest(BaseModel):
        kind: Optional[str] = None
        station_id: Optional[str] = None
        confidence_below: Optional[float] = None
        include_disagreements: Optional[bool] = None
        include_deferred: Optional[bool] = None
        force: Optional[bool] = False

    class SettingsUpdateRequest(BaseModel):
        changes: Optional[list] = None

    class ChannelRequest(BaseModel):
        id: Optional[str] = None
        unit: Optional[str] = None
        marine: Optional[bool] = None
        enabled: Optional[bool] = None
        driver: Optional[dict] = None
        qc: Optional[dict] = None

    class TargetSpeciesRequest(BaseModel):
        name: Optional[str] = None

    class SecretsRequest(BaseModel):
        values: Optional[dict] = None

    class StationCreateRequest(BaseModel):
        station_name: Optional[str] = None
        environment_type: Optional[str] = None
        habitat: Optional[str] = None

    class ProvisionRequest(BaseModel):
        host: Optional[str] = None
        user: Optional[str] = None
        port: Optional[int] = None

    class ObservationDeleteRequest(BaseModel):
        ids: Optional[list] = None

    class CorrectionRequest(BaseModel):
        verdict: Optional[str] = None
        detection_id: Optional[str] = None
        modality: Optional[str] = None
        gbif_usage_key: Optional[str] = None
        reason: Optional[str] = None
        corrector: Optional[str] = None

    class ModelProbeRequest(BaseModel):
        path: Optional[str] = None
        kind: Optional[str] = None
        labels_path: Optional[str] = None
        field: Optional[str] = None

    class FrameReviewRequest(BaseModel):
        verdict: Optional[str] = None  # accurate / inaccurate / cleared
        corrector: Optional[str] = None
        reason: Optional[str] = None

    # -- meta ------------------------------------------------------------

    @app.get(f"{API_PREFIX}/health")
    def health():
        return {"status": "ok", "time_utc": _utc_now_iso(), "timezone_display": str(settings.resolve_timezone())}

    # -- stations --------------------------------------------------------

    @app.get(f"{API_PREFIX}/stations")
    def stations():
        return db.list_stations()

    @app.get(f"{API_PREFIX}/stations/{{station_id}}")
    def station(station_id):
        row = db.get_station(station_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"no station with id {station_id}")
        return row

    # -- detections (visual events plus the desktop verification verdict) --

    # The model that made each call, as stored on the event when it was captured:
    # the screening model for a visual event, the sound model for an acoustic one.
    # Old records keep whatever they were stored with, and an empty value is its
    # own choice, "not recorded", so those events stay reachable.
    _MODEL_NOT_RECORDED = "__not_recorded__"

    def _model_field(trigger: str) -> str:
        return "screening_model_version" if trigger == "vision" else "acoustic_model_version"

    def _events_page(trigger, station_id, since, until, sp, model, limit, offset) -> tuple:
        if not model:
            total = db.count_observations(station_id=station_id, since=since, until=until, species=sp, trigger=trigger)
            rows = db.list_observations(station_id=station_id, since=since, until=until, species=sp,
                                        trigger=trigger, limit=limit, offset=offset)
            return total, rows
        field = _model_field(trigger)
        wanted = None if model == _MODEL_NOT_RECORDED else model
        every = db.list_observations(station_id=station_id, since=since, until=until, species=sp, trigger=trigger)
        matching = [r for r in every if ((r.get(field) or "").strip() or None) == wanted]
        return len(matching), matching[offset: offset + limit]

    # -- one identity per species, and verification read per gate ---------

    def _taxon_book():
        """A read-only taxon book over the backbone index, the label map and the species cache."""
        from audtheia.analysis.taxa import TaxonBook

        return TaxonBook.for_settings(settings, db)

    def _attach_identity(book, children: list) -> None:
        """Resolve each detection's label to its identity, in place, without changing the record."""
        for c in children:
            c["identity"] = book.identify(c)

    def _deleted_meanwhile(obs: dict, children: list) -> bool:
        """Whether an event in a page being built was deleted while it was read.

        A page reads its events first and each event's detections after, so an
        event deleted in between came back with no detections and showed for a
        moment as "no resolved taxon". Only an event with no detections is checked
        again, so the extra read is rare.
        """
        return not children and db.get_observation(obs["id"]) is None

    def _attach_corrections(observation_id: str, children: list) -> None:
        """Give each detection the expert verdict that currently stands on it, in place.

        A verdict on one detection is a verdict on one species, because an event
        stores one detection per species. Only verdicts that name a detection are
        attached here; a verdict on the whole event stays on the event itself.
        """
        try:
            rows = db.corrections_for_observation(observation_id)
        except sqlite3.OperationalError:
            rows = []
        latest: dict = {}
        for row in rows:
            target = row.get("detection_id")
            if target is not None and target not in latest:
                latest[target] = row
        for c in children:
            c["correction"] = latest.get(c.get("id"))

    def _describe_identities(book, items: list, field_name: str) -> None:
        """Replace each attached identity with its display form, once every label is known.

        Common names are gathered as labels are resolved, so the names are written
        only after the whole page was identified.
        """
        for item in items:
            for c in item.get(field_name) or []:
                c["identity"] = book.describe(c.get("identity"))

    _verifier_labels_cache: dict = {}

    def _verification_context() -> dict:
        """The clearing floors in force and the desktop verifiers configured now.

        Each visual verifier's labels are read once per model file and kept until
        the file changes, so a page of cards never loads a model. label_sets maps
        each configured verifier's version to its labels, so a verdict is read
        against the labels of the model that wrote it.
        """
        from audtheia.inference import visual_verifiers
        from audtheia.inference.perch_onnx import acoustic_verifier_configured

        slot = visual_verifiers.choice(settings, None)
        ctx = {"floors": _verdicts.floors(settings), "verifier_configured": slot is not None,
               "verifier_version": visual_verifiers.version(settings, slot), "label_sets": {}}
        sound = (settings.raw.get("desktop_models", {}) or {}).get("acoustic_perch") or {}
        ctx["acoustic_verifier_configured"] = acoustic_verifier_configured(settings)
        ctx["acoustic_verifier_version"] = (sound.get("version") or None) if ctx["acoustic_verifier_configured"] else None
        for each in visual_verifiers.SLOTS:
            entry = (settings.raw.get("desktop_models", {}) or {}).get(each) or {}
            path = entry.get("path")
            if not path:
                continue
            model_path = Path(path) if Path(path).is_absolute() else Path(settings.repo_root) / path
            try:
                stamp = (each, str(model_path), model_path.stat().st_mtime)
            except OSError:
                continue
            if stamp not in _verifier_labels_cache:
                for old in [k for k in _verifier_labels_cache if k[0] == each]:
                    _verifier_labels_cache.pop(old, None)
                try:
                    _verifier_labels_cache[stamp] = visual_verifiers.label_set(settings, each)
                except Exception:  # noqa: BLE001 - the label set is a disclosure aid only
                    _verifier_labels_cache[stamp] = (visual_verifiers.version(settings, each), None)
            found_version, labels = _verifier_labels_cache[stamp]
            if found_version:
                ctx["label_sets"][found_version] = labels
        return ctx

    def _verification_view(obs: dict, verification, children: list, ctx: dict, book) -> dict:
        """How a card reads an event's verification: its gate, its state and one sentence."""
        from audtheia.analysis.taxa import LabelIdentities

        written_by = (verification or {}).get("rfdetr_version")
        labels = (ctx.get("label_sets") or {}).get(written_by)
        identities = LabelIdentities(labels, book) if labels is not None else None
        state = _verdicts.classify(obs, verification)
        state["reading"] = _verdicts.describe(
            obs, verification, children=children, floors_in_force=ctx.get("floors"),
            verifier_configured=ctx.get("verifier_configured"),
            verifier_version=written_by if labels is not None else ctx.get("verifier_version"),
            verifier_identities=identities, book=book)
        state["reverifiable"] = bool(state["state"] in ("not_run", "pending", "not_verified")
                                     and state["gate"] == _verdicts.GATE_TWO_MODEL
                                     and ctx.get("verifier_configured"))
        return state

    def _models_present(trigger: str, station_id) -> list:
        field = _model_field(trigger)
        counts: dict = {}
        for row in db.list_observations(station_id=station_id, trigger=trigger):
            key = (row.get(field) or "").strip() or None
            counts[key] = counts.get(key, 0) + 1
        return [{"version": k, "value": k if k is not None else _MODEL_NOT_RECORDED,
                 "label": k if k is not None else "model version not recorded", "count": n}
                for k, n in sorted(counts.items(), key=lambda kv: (kv[0] is None, (kv[0] or "").lower()))]

    @app.get(f"{API_PREFIX}/detections")
    def detections(station_id: str | None = Query(default=None), since: str | None = Query(default=None),
                   until: str | None = Query(default=None), species: str | None = Query(default=None),
                   model: str | None = Query(default=None),
                   limit: int = Query(default=100, ge=1, le=100000), offset: int = Query(default=0, ge=0)):
        sp = species.strip() if species and species.strip() else None
        # The Detections view is visual events only; acoustic events live on the
        # Audio tab, so they are never mixed into this list.
        total, rows = _events_page("vision", station_id, since, until, sp, (model or "").strip() or None, limit, offset)
        # Built once per request, not per card: the accuracy lookup Model trust
        # needs is derived from the whole reviewed record and is the same for
        # every event in the page.
        trust_index = db.event_trust_index()
        out = []
        with _taxon_book() as book:
            ctx = _verification_context()
            for obs in rows:
                item = dict(obs)
                children = db.list_child_detections(obs["id"])
                if _deleted_meanwhile(obs, children):
                    continue
                _attach_identity(book, children)
                _attach_corrections(obs["id"], children)
                item["vision_detections"] = [c for c in children if c.get("modality") == "vision"]
                item["verification"] = db.get_observation_verification(obs["id"])
                item["verification_view"] = _verification_view(obs, item["verification"], children, ctx, book)
                # The expert's current position on this event, so a card can show a
                # reviewed identification instead of a model percentage without a
                # second request per card.
                item["correction"] = db.latest_correction(obs["id"])
                # Model trust for the card chip: shown only when computable, otherwise
                # a clear "not yet rated" carrying its reason. Inference, model-tagged.
                item["event_trust"] = _event_trust(obs, children, trust_index)
                out.append(item)
            _describe_identities(book, out, "vision_detections")
        return {"items": out, "total": total, "limit": limit, "offset": offset}

    # Registered before '/detections/{observation_id}' so the literal path is not
    # captured as an id. Returns the full species list for the filter dropdown.
    @app.get(f"{API_PREFIX}/detections/species")
    def detection_species(station_id: str | None = Query(default=None)):
        return db.list_species(station_id=station_id, modality="vision")

    @app.get(f"{API_PREFIX}/detections/models")
    def detection_models(station_id: str | None = Query(default=None)):
        """The screening model versions present on visual events, for the Model filter."""
        return _models_present("vision", station_id)

    @app.post(f"{API_PREFIX}/detections/delete")
    def delete_detections(request: ObservationDeleteRequest):
        """Delete one or more observations and their stored media.

        Removing an observation cascades in the database to its child detections,
        environmental readings, verification, interpretations, expert corrections,
        frame reviews, box corrections, skill flags and pattern links. The stored
        frame, the event's own frame folder and the audio clip are then removed
        from disk, guarded by the same in-data-directory check the media route
        uses, so nothing outside the data directory is ever touched. The site
        baseline cells the deleted readings fed are recomputed from the readings
        that remain, and a cell left with none is removed. A candidate pattern
        that rested on a deleted event is withdrawn with when and why, never
        deleted. Unknown ids are ignored.
        """
        import shutil

        ids = [str(i) for i in (request.ids or []) if i]
        if not ids:
            raise HTTPException(status_code=400, detail="no observation ids were given to delete")
        doomed = [o for o in (db.get_observation(i) for i in ids) if o]
        cells = [(o["station_id"], r.get("channel"), o.get("first_seen"))
                 for o in doomed for r in db.list_environmental_readings(o["id"])]
        result = db.delete_observations(ids)
        data_dir = Path(settings.path("data_dir")).resolve()
        folders_removed = 0
        try:
            visual_dir = Path(settings.path("detections_visual_dir"))
            if not visual_dir.is_absolute():
                visual_dir = Path(settings.repo_root) / visual_dir
            visual_dir = visual_dir.resolve()
        except Exception:  # noqa: BLE001 - no configured folder means no event folders to remove
            visual_dir = None
        deleted_ids = set(result.get("deleted", []))
        for o in doomed:
            name = str(o.get("event_name") or "")
            if visual_dir is None or o["id"] not in deleted_ids or not name or "/" in name or "\\" in name:
                continue
            folder = visual_dir / name
            if folder.is_symlink() or not folder.is_dir():
                continue
            if data_dir in folder.resolve().parents and folder.resolve().parent == visual_dir:
                try:
                    shutil.rmtree(folder)
                    folders_removed += 1
                except OSError:
                    pass
        # A cell whose readings were all deleted is removed by the refresh, so the
        # site gist never summarizes data that no longer exists.
        baselines_refreshed = 0
        if cells:
            try:
                from audtheia.analysis.dream import DreamEngine

                baselines_refreshed = DreamEngine(settings=settings, db=db).refresh_cells(cells)
            except Exception:  # noqa: BLE001 - the next pass refreshes them; deletion already succeeded
                baselines_refreshed = 0
        media_removed = 0
        for rel in result.get("media", []):
            try:
                raw = Path(rel)
                target = (raw if raw.is_absolute() else Path(settings.repo_root) / raw).resolve()
            except (OSError, ValueError):
                continue
            if (target == data_dir or data_dir in target.parents) and target.is_file():
                try:
                    target.unlink()
                    media_removed += 1
                except OSError:
                    pass
        return {
            "status": "deleted",
            "ids": result.get("deleted", []),
            "count": len(result.get("deleted", [])),
            "media_removed": media_removed,
            "frame_folders_removed": folders_removed,
            "baseline_cells_refreshed": baselines_refreshed,
            # Candidate patterns that rested on a deleted event are withdrawn, not
            # deleted. None means the database needs the withdrawal migration.
            "patterns_withdrawn": result.get("patterns_withdrawn"),
            "note": (None if result.get("patterns_withdrawn") is not None else
                     "candidate patterns could not be withdrawn because the database predates withdrawal; "
                     "run scripts/migrate_add_pattern_withdrawn.py"),
        }

    @app.get(f"{API_PREFIX}/detections/{{observation_id}}")
    def detection_detail(observation_id):
        obs = db.get_observation(observation_id)
        if obs is None:
            raise HTTPException(status_code=404, detail=f"no observation with id {observation_id}")
        children = db.list_child_detections(observation_id)
        verification = db.get_observation_verification(observation_id)
        with _taxon_book() as book:
            _attach_identity(book, children)
            view = _verification_view(obs, verification, children, _verification_context(), book)
            for c in children:
                c["identity"] = book.describe(c.get("identity"))
        return {
            "observation": obs,
            "vision_detections": [c for c in children if c.get("modality") == "vision"],
            "audio_detections": [c for c in children if c.get("modality") == "audio"],
            "environment": db.list_environmental_readings(observation_id),
            "verification": verification,
            "verification_view": view,
            "interpretations": db.list_interpretations(observation_id),
            "skill_flags": db.list_skill_flags(observation_id),
            # Model trust for the modal's "how these numbers were derived" block,
            # shown beside salience and labelled inference. The detection evidence
            # here is salience's own D; the accuracy is the per-species figure for
            # the model that produced the headline call.
            "event_trust": _event_trust(obs, children, db.event_trust_index()),
        }

    _frames_cache: dict = {}
    _frames_cache_lock = threading.Lock()

    def _event_frames_on_disk(obs):
        """Read an event's saved frames and per-frame species distribution.

        Returns (manifest, frames, distribution). Empty frames and distribution
        when the event has no representative frame or its files are absent.
        Raises 400 if the stored frame path escapes the data directory. This is
        shared by the frames read and the review write so both agree on the exact
        frame set, and therefore on the curated count and trust computed from it.
        """
        rep = obs.get("representative_frame")
        if not rep:
            return None, [], []

        data_dir = Path(settings.path("data_dir")).resolve()
        rep_path = Path(rep)
        rep_abs = (rep_path if rep_path.is_absolute() else Path(settings.repo_root) / rep_path).resolve()
        if data_dir not in rep_abs.parents and rep_abs != data_dir:
            raise HTTPException(status_code=400, detail="frame path is outside the data directory")
        event_dir = rep_abs.parent

        manifest = None
        manifest_file = event_dir / "annotations.json"
        if manifest_file.is_file():
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = None

        index_file = event_dir / "annotations.jsonl"
        # A long track's index runs to thousands of lines, and every frame verdict
        # needs it, so a parsed index is kept until its file changes. Each caller
        # gets its own copies, so one cannot alter what another reads.
        try:
            st = index_file.stat()
            cache_key = (str(index_file), st.st_mtime_ns, st.st_size)
        except OSError:
            cache_key = None
        cached = _frames_cache.get(str(index_file)) if cache_key else None
        if cached is not None and cached[0] == cache_key:
            frames_c, dist_c = cached[1], cached[2]
            return manifest, [dict(f) for f in frames_c], [dict(d) for d in dist_c]

        frames = []
        if index_file.is_file():
            try:
                lines = index_file.read_text(encoding="utf-8").splitlines()
            except OSError:
                lines = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                fname = rec.get("file")
                if not fname:
                    continue
                frame_abs = (event_dir / fname).resolve()
                try:
                    rel = frame_abs.relative_to(Path(settings.repo_root)).as_posix()
                except ValueError:
                    rel = str(frame_abs)
                frame = {
                    "index": rec.get("index"),
                    "path": rel,
                    "captured_at": rec.get("captured_at"),
                    "confidence": rec.get("confidence"),
                    "class_name": rec.get("class_name"),
                }
                bbox = rec.get("bbox_xyxy") or []
                if len(bbox) == 4:
                    x1, y1, x2, y2 = bbox
                    frame["bbox_x"] = x1
                    frame["bbox_y"] = y1
                    frame["bbox_w"] = x2 - x1
                    frame["bbox_h"] = y2 - y1
                frames.append(frame)

        # The per-frame species distribution, from the model's own per-frame class
        # names, turns a strip that flickers between similar species into a summary
        # an expert reads at a glance and is what surfaces a genuinely mixed track.
        dist_counts: dict = {}
        for f in frames:
            name = f.get("class_name")
            if name:
                dist_counts[name] = dist_counts.get(name, 0) + 1
        distribution = [
            {"class_name": name, "count": n}
            for name, n in sorted(dist_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        if cache_key is not None:
            with _frames_cache_lock:
                if len(_frames_cache) >= 32:
                    _frames_cache.pop(next(iter(_frames_cache)))
                _frames_cache[str(index_file)] = (cache_key, [dict(f) for f in frames],
                                                  [dict(d) for d in distribution])
        return manifest, frames, distribution

    def _frame_review_summary(observation_id, frames, distribution):
        """The curated review summary the interface shows above the frame strip.

        The measured numbers on the observation are never changed by a review; the
        curated count subtracts only the frames explicitly marked inaccurate,
        leaving accurate and not-yet-reviewed frames in the trusted set. Built the
        same way for both the frames read and the review write, so the summary a
        toggle returns is identical to the one a reload would show.
        """
        summary = db.frame_review_summary(observation_id)
        total = len(frames)
        inaccurate = summary.get("inaccurate", 0)
        curated = max(0, total - inaccurate)
        return {
            "total_frames": total,
            "accurate": summary.get("accurate", 0),
            "inaccurate": inaccurate,
            "reviewed": summary.get("reviewed", 0),
            "curated_frame_count": curated,
            # Share of frames not marked inaccurate. 1.0 when nothing is flagged,
            # 0.0 when every frame is. The pass and analytics read this as the
            # event's trust weight; it never overwrites a measured value.
            "trust": (curated / total) if total else None,
            # A derived display hint only: the track carried more than one species
            # across its frames. Not a stored verdict and not a taxonomic claim.
            "multiple_candidates": len(distribution) > 1,
        }

    @app.get(f"{API_PREFIX}/detections/{{observation_id}}/frames")
    def detection_frames(observation_id):
        """Return every stored frame of an event with its per-frame annotation.

        The capture pipeline writes each detected frame to the event directory and
        appends one line per frame to `annotations.jsonl` (index, timestamp,
        confidence, box), alongside an `annotations.json` manifest. This read-only
        endpoint surfaces both so the interface can audit an observation's stats
        (the frame count, the true duration, and the per-frame confidences) rather
        than asking the scientist to trust them. Boxes are converted to the same
        x/y/w/h form the card overlay uses. Nothing is written or deleted.
        """
        obs = db.get_observation(observation_id)
        if obs is None:
            raise HTTPException(status_code=404, detail=f"no observation with id {observation_id}")
        manifest, frames, distribution = _event_frames_on_disk(obs)
        skill_flags = db.list_skill_flags(observation_id)
        if not frames:
            return {"observation": obs, "manifest": manifest, "frames": [],
                    "distribution": [], "review_summary": _frame_review_summary(observation_id, [], []),
                    "skill_flags": skill_flags}

        # Attach the current expert verdict to each frame for the strip display.
        reviews = {
            r["frame_index"]: r["verdict"]
            for r in db.frame_reviews_for_observation(observation_id)
        }
        for f in frames:
            verdict = reviews.get(f.get("index"))
            f["review"] = verdict if verdict in ("accurate", "inaccurate") else None

        return {
            "observation": obs,
            "manifest": manifest,
            "frames": frames,
            "distribution": distribution,
            "review_summary": _frame_review_summary(observation_id, frames, distribution),
            "skill_flags": skill_flags,
        }

    @app.post(f"{API_PREFIX}/detections/{{observation_id}}/frames/{{frame_index}}/review", status_code=201)
    def review_frame(observation_id, frame_index: int, request: FrameReviewRequest):
        """Record one expert verdict on one saved frame of an event.

        Nothing measured is modified. The event's frame_count, duration,
        confidence and salience stay exactly as captured; this appends a separate
        human claim about one frame, with its own provenance. A change of mind is
        another append, so the review history stays legible. 'cleared' retracts
        an earlier verdict, returning the frame to unreviewed. The response
        carries the same full curated summary the frames read returns, so the
        interface updates the kept count and the trust weight live on each toggle.
        """
        obs = db.get_observation(observation_id)
        if obs is None:
            raise HTTPException(status_code=404, detail=f"no observation with id {observation_id}")
        if frame_index < 0:
            raise HTTPException(status_code=400, detail="frame_index must be zero or greater")
        verdict = (request.verdict or "").strip()
        if verdict not in _FRAME_REVIEW_VERDICTS:
            raise HTTPException(
                status_code=400,
                detail=f"verdict must be one of {', '.join(_FRAME_REVIEW_VERDICTS)}",
            )
        stored = db.add_frame_review(
            observation_id,
            frame_index,
            verdict=verdict,
            corrector=(request.corrector or "").strip() or _DEFAULT_CORRECTOR,
            reason=(request.reason or "").strip() or None,
        )
        _, frames, distribution = _event_frames_on_disk(obs)
        return {"review": stored, "review_summary": _frame_review_summary(observation_id, frames, distribution)}

    @app.post(f"{API_PREFIX}/detections/{{observation_id}}/frames/review-all", status_code=201)
    def review_all_frames(observation_id, request: FrameReviewRequest):
        """Record one verdict on every saved frame of an event at once.

        This backs the "mark all accurate" action, so a reviewer accepts the
        whole event in one step and then only has to mark the few wrong frames,
        whose later per-frame verdict wins on read. Nothing measured is modified;
        each frame gets its own appended human claim, exactly like a single
        review. The response carries the same curated summary the frames read
        returns, so the interface updates live.
        """
        obs = db.get_observation(observation_id)
        if obs is None:
            raise HTTPException(status_code=404, detail=f"no observation with id {observation_id}")
        verdict = (request.verdict or "").strip()
        if verdict not in _FRAME_REVIEW_VERDICTS:
            raise HTTPException(
                status_code=400,
                detail=f"verdict must be one of {', '.join(_FRAME_REVIEW_VERDICTS)}",
            )
        _, frames, distribution = _event_frames_on_disk(obs)
        indices = [f.get("index") for f in frames if f.get("index") is not None]
        written = db.add_frame_reviews_bulk(
            observation_id, indices,
            verdict=verdict,
            corrector=(request.corrector or "").strip() or _DEFAULT_CORRECTOR,
        )
        return {"written": written, "review_summary": _frame_review_summary(observation_id, frames, distribution)}

    # -- box corrections: an expert's own boxes for training -------------

    def _frame_for_boxes(observation_id: str, frame_index: int) -> tuple:
        obs = db.get_observation(observation_id)
        if obs is None:
            raise HTTPException(status_code=404, detail=f"no observation with id {observation_id}")
        _, frames, _ = _event_frames_on_disk(obs)
        frame = next((f for f in frames if f.get("index") == frame_index), None)
        if frame is None:
            raise HTTPException(status_code=404, detail=f"the event has no saved frame {frame_index}")
        path = Path(frame["path"])
        path = path if path.is_absolute() else Path(settings.repo_root) / path
        try:
            from PIL import Image

            with Image.open(path) as img:
                width, height = img.size
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=f"the frame image could not be read: {exc}") from exc
        model_box = None
        if frame.get("bbox_w") is not None:
            model_box = [frame["bbox_x"], frame["bbox_y"], frame["bbox_x"] + frame["bbox_w"],
                         frame["bbox_y"] + frame["bbox_h"]]
        return obs, frame, width, height, model_box

    def _boxes_state(observation_id: str, frame_index: int, model_box) -> dict:
        rows = [r for r in db.frame_boxes_for_observation(observation_id) if r["frame_index"] == frame_index]
        return {"model_box": model_box, "corrections": rows}

    @app.get(f"{API_PREFIX}/detections/{{observation_id}}/frames/{{frame_index}}/boxes")
    def frame_boxes(observation_id, frame_index: int):
        """The model's box on one frame and the current expert correction of each box."""
        _obs, frame, width, height, model_box = _frame_for_boxes(observation_id, frame_index)
        out = _boxes_state(observation_id, frame_index, model_box)
        out.update({"frame_width": width, "frame_height": height, "path": frame["path"],
                    "class_name": frame.get("class_name")})
        return out

    @app.post(f"{API_PREFIX}/detections/{{observation_id}}/frames/{{frame_index}}/boxes", status_code=201)
    def correct_frame_box(observation_id, frame_index: int, request: dict = Body(default={})):
        """Append one expert box correction for training. The captured frame and its boxes never change.

        adjust replaces a box with the expert's geometry, add draws a box the model
        missed with a taxon chosen from the backbone search, remove drops a box, and
        cleared retracts the expert's last word on a box so the model's box stands again.
        """
        _obs, _frame, width, height, model_box = _frame_for_boxes(observation_id, frame_index)
        action = request.get("action")
        if action not in ("adjust", "add", "remove", "cleared"):
            raise HTTPException(status_code=422, detail="action must be adjust, add, remove or cleared.")
        current = {r["box_key"]: r for r in db.frame_boxes_for_observation(observation_id)
                   if r["frame_index"] == frame_index}
        box_key = None
        if action != "add":
            box_key = str(request.get("box_key") or "model")
            if box_key == "model":
                if model_box is None:
                    raise HTTPException(status_code=422, detail="this frame has no model box to correct.")
            elif box_key not in current:
                raise HTTPException(status_code=422, detail="that box is not on this frame.")
        coords = None
        if action in ("adjust", "add"):
            xyxy = request.get("xyxy")
            try:
                coords = [float(v) for v in xyxy]
            except (TypeError, ValueError):
                coords = None
            if not coords or len(coords) != 4 or not all(math.isfinite(v) for v in coords):
                raise HTTPException(status_code=422, detail="give the box as four numbers: left, top, right, bottom.")
            x1, y1, x2, y2 = coords
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise HTTPException(status_code=422, detail=(
                    f"the box must lie inside the {width} by {height} frame, with right after left and bottom after top."))
        name = usage = snapshot = None
        if action == "adjust" and box_key != "model":
            # An expert's own box is moved by drawing it again under the same lineage,
            # keeping its taxon, so the newest drawing is the one the dataset uses.
            previous = current[box_key]
            if previous.get("action") != "add":
                raise HTTPException(status_code=422, detail="that box was removed; draw a new one instead.")
            action = "add"
            name, usage = previous.get("corrected_scientific_name"), previous.get("corrected_gbif_usage_key")
            snapshot = previous.get("gbif_snapshot_date")
        elif action == "add":
            resolved = _resolve_usage_key(settings, str(request.get("gbif_usage_key") or "").strip()) \
                if request.get("gbif_usage_key") else None
            if resolved is None:
                raise HTTPException(status_code=422, detail="choose the taxon of the new box from the backbone search.")
            name, usage, snapshot = resolved["scientific_name"], str(resolved["usage_key"]), resolved.get("snapshot_date")
        row = db.add_frame_box_correction(
            observation_id, frame_index, action=action, box_key=box_key,
            corrector=str(request.get("corrector") or "").strip() or _DEFAULT_CORRECTOR,
            x1=coords[0] if coords else None, y1=coords[1] if coords else None,
            x2=coords[2] if coords else None, y2=coords[3] if coords else None,
            frame_width=width if coords else None, frame_height=height if coords else None,
            corrected_scientific_name=name, corrected_gbif_usage_key=usage, gbif_snapshot_date=snapshot,
            reason=str(request.get("reason") or "").strip() or None)
        out = _boxes_state(observation_id, frame_index, model_box)
        out["box"] = row
        return out

    # -- expert corrections ----------------------------------------------

    @app.get(f"{API_PREFIX}/species/search")
    def species_search(q: str | None = Query(default=None)):
        """Prefix search over the shipped taxonomic backbone.

        This is the only way a corrected name can enter the record. The caller
        gets back usage keys, and the correction endpoint accepts nothing else,
        so a typo cannot become a taxon. Synonyms are returned with the accepted
        name they resolve to, because an expert who types a name they learned
        thirty years ago should still find the taxon it became.

        An absent index is not an error. The confirm and reject verdicts need no
        index at all, so a missing one degrades relabelling rather than breaking
        review, and the interface can say so plainly instead of failing.
        """
        term = (q or "").strip().lower()
        if len(term) < 2:
            return {"results": [], "index_available": True}

        index_path = _gbif_index_path(settings)
        if not index_path.is_file():
            return {"results": [], "index_available": False}

        # Read-only, and the LIKE pattern is escaped so a name containing a
        # wildcard character is searched for literally rather than matching
        # everything.
        pattern = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        try:
            conn = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
        except sqlite3.Error:
            return {"results": [], "index_available": False}
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT usage_key, canonical_name, scientific_name, status, accepted_name "
                "FROM taxon_index WHERE name_lower LIKE ? ESCAPE '\\' "
                "ORDER BY LENGTH(canonical_name), canonical_name LIMIT ?",
                (pattern, _SPECIES_SEARCH_LIMIT),
            ).fetchall()
        except sqlite3.Error:
            return {"results": [], "index_available": False}
        finally:
            conn.close()

        return {
            "results": [
                {
                    "usage_key": r["usage_key"],
                    "canonical_name": r["canonical_name"],
                    "scientific_name": r["scientific_name"],
                    "status": r["status"],
                    "accepted_name": r["accepted_name"],
                }
                for r in rows
            ],
            "index_available": True,
        }

    # -- species data setup (the taxonomic index and the reference fetch) -
    # These two guided actions replace the command-line setup scripts, so a
    # non-programmer can prepare species naming and conservation data from the
    # interface. Each runs in the background because it takes minutes, and the
    # interface polls its status endpoint. The reference fetch is the single
    # user-initiated online step in the desktop app; the detection and report
    # paths remain fully offline.

    @app.get(f"{API_PREFIX}/species/index/status")
    def species_index_status():
        """Whether the taxonomic index exists, and any build in progress."""
        index_path = _gbif_index_path(settings)
        backbone = _backbone_file(settings)
        return {
            "job": _job_snapshot("species_index"),
            "index_present": index_path.is_file(),
            "index_names": _index_name_count(index_path),
            "backbone_present": backbone.is_file(),
            "backbone_path": str(backbone),
        }

    @app.post(f"{API_PREFIX}/species/index/build", status_code=202)
    def species_index_build(force: bool = Query(default=False)):
        """Build the taxonomic index from the shipped backbone, in the background.

        Relabelling a detection to a corrected species searches this index, so
        this is what turns relabelling on for a fresh install. Confirm, reject,
        and per-frame review need no index and work without it.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="the species index is built on the desktop; this node is not the desktop.")
        backbone = _backbone_file(settings)
        if not backbone.is_file():
            raise HTTPException(
                status_code=422,
                detail=(f"the GBIF backbone file was not found at {backbone}. "
                        "Fetch it with the setup step first, then build the index."),
            )
        index_path = _gbif_index_path(settings)
        if index_path.is_file() and not force:
            raise HTTPException(
                status_code=409,
                detail="a taxonomic index already exists; pass force to rebuild it from the backbone.",
            )

        def _target(update):
            module = _load_script_module(settings, "build_gbif_index")

            def _progress(pct, scanned, kept):
                update(progress=round(pct / 100.0, 4),
                       message=f"scanned {scanned:,} rows, kept {kept:,}")

            names = module.build(backbone, index_path, on_progress=_progress)
            return {"names": names}

        if not _start_background_job("species_index", _target):
            raise HTTPException(status_code=409, detail="an index build is already running.")
        return {"started": True, "job": _job_snapshot("species_index")}

    @app.get(f"{API_PREFIX}/species/reference/status")
    def species_reference_status():
        """How much reference data is on file, and what a fetch would cover."""
        target = sorted({
            name.strip()
            for station in settings.stations()
            for name in (station.get("target_species") or [])
            if isinstance(name, str) and name.strip()
        })
        # The fetch also covers the taxa already detected in the record, so it
        # works for a deployment that captured before declaring target species.
        detected = db.list_detected_taxa()
        return {
            "job": _job_snapshot("species_reference"),
            "references_stored": len(db.list_species_reference()),
            "target_species": target,
            "detected_species": sorted(detected),
            "iucn_token_present": bool(settings.secrets.get("iucn_api_key")),
        }

    def _stamp_existing_observations() -> int:
        """Fill the reference snapshot dates on already-captured records.

        New captures stamp their taxonomy snapshot at capture, but records taken
        before their species reference was fetched carry none. This completes them
        from the reference cache after a fetch: for each record still missing the
        dates, it matches its dominant taxon's label to a fetched reference and,
        only when the date is still unset, stamps it. It never overwrites a value
        and never touches a measured field, and a taxon with no matching reference
        is left unchanged. Returns how many records it completed.
        """
        stamped = 0
        for obs in db.list_observations():
            # Skip only a record that already has both dates. A record with one
            # date but not the other (for example a GBIF date stamped before the
            # conservation status could be fetched) is still processed, so the
            # missing date is filled independently.
            if obs.get("gbif_snapshot_date") and obs.get("iucn_fetch_date"):
                continue
            children = db.list_child_detections(obs["id"])
            if not children:
                continue
            dominant = max(children, key=lambda c: c.get("confidence") or 0.0)
            name = dominant.get("scientific_name") or dominant.get("common_name")
            ref = db.find_species_reference_by_name(name)
            if not ref or not (ref.get("gbif_snapshot_date") or ref.get("iucn_fetch_date")):
                continue
            if db.stamp_observation_snapshot(obs["id"], ref.get("gbif_snapshot_date"), ref.get("iucn_fetch_date")):
                stamped += 1
        return stamped

    @app.post(f"{API_PREFIX}/species/reference/fetch", status_code=202)
    def species_reference_fetch(refresh: bool = Query(default=False)):
        """Fetch GBIF and IUCN reference data for the stations' target species.

        GBIF naming and the global occurrence count need no account. The IUCN
        token, when present, only adds the Red List conservation status; without
        it that one field is left blank and reported, and everything else still
        fetches. After the fetch, this also stamps the taxonomy snapshot onto
        already-captured records whose taxon now has a reference, so the versions
        panel fills for both new and existing detections whose label matches a
        fetched name. This is a user-initiated online setup step, distinct from
        the offline detection and report paths.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="reference data is fetched on the desktop; this node is not the desktop.")

        def _target(update):
            import types
            module = _load_script_module(settings, "bootstrap_fetch_species")
            # Cover the taxa actually detected in the record in addition to the
            # configured target species, so the fetch fills reference data for a
            # deployment that captured before declaring any targets. The script
            # unions these with each station's target_species and deduplicates.
            detected = db.list_detected_taxa()
            args = types.SimpleNamespace(station_id=None, species=detected or None, from_file=None, refresh=refresh)
            client = _species_fetch_client_factory() if _species_fetch_client_factory else None
            update(message="contacting GBIF"
                   + (" and IUCN" if settings.secrets.get("iucn_api_key") else " (no IUCN token, conservation status will be blank)"))
            outcome = dict(module.run(settings, client=client, args=args) or {})
            update(message="stamping snapshot dates on existing records")
            outcome["stamped_existing"] = _stamp_existing_observations()
            return outcome

        if not _start_background_job("species_reference", _target):
            raise HTTPException(status_code=409, detail="a reference fetch is already running.")
        return {"started": True, "job": _job_snapshot("species_reference")}

    @app.get(f"{API_PREFIX}/observations/{{observation_id}}/corrections")
    def observation_corrections(observation_id):
        obs = db.get_observation(observation_id)
        if obs is None:
            raise HTTPException(status_code=404, detail=f"no observation with id {observation_id}")
        return {"corrections": db.corrections_for_observation(observation_id)}

    @app.post(f"{API_PREFIX}/observations/{{observation_id}}/correct", status_code=201)
    def correct_observation(observation_id, request: CorrectionRequest):
        """Record one expert judgement about one claim.

        Nothing the model wrote is touched. The screening confidence, the field
        species call, and the desktop verification verdict all stay exactly as
        their producers recorded them; this appends a separate assertion with
        its own provenance. A change of mind is another append, so the review
        history stays legible rather than being flattened into a final state.

        A relabel must arrive as a usage key the backbone returned. Free text is
        refused outright, because a correction that cannot be resolved to a real
        taxon is worth less than no correction at all.
        """
        obs = db.get_observation(observation_id)
        if obs is None:
            raise HTTPException(status_code=404, detail=f"no observation with id {observation_id}")

        verdict = (request.verdict or "").strip()
        if verdict not in _CORRECTION_VERDICTS:
            raise HTTPException(
                status_code=400,
                detail=f"verdict must be one of {', '.join(_CORRECTION_VERDICTS)}",
            )

        modality = (request.modality or "").strip() or None
        if modality is not None and modality not in ("vision", "audio"):
            raise HTTPException(status_code=400, detail="modality must be vision or audio")

        detection_id = (request.detection_id or "").strip() or None
        children = db.list_child_detections(observation_id)
        if detection_id is not None:
            known = {c["id"] for c in children}
            if detection_id not in known:
                raise HTTPException(
                    status_code=400,
                    detail=f"detection {detection_id} does not belong to observation {observation_id}",
                )
        elif len(children) > 1:
            # A verdict on the whole event cannot say which species it is about,
            # so on an event with more than one detection it would read as a
            # judgement on every species at once. Each species is judged on its
            # own detection instead, which is what model trust, the training
            # export and the longitudinal pass all read.
            raise HTTPException(
                status_code=400,
                detail="this event holds more than one detection, so review each species on its own",
            )

        usage_key = (request.gbif_usage_key or "").strip() or None
        if verdict == "reject" and usage_key is not None:
            raise HTTPException(
                status_code=400,
                detail="a rejection asserts that nothing is present, so it cannot carry a species",
            )
        if verdict == "relabel" and usage_key is None:
            raise HTTPException(
                status_code=400,
                detail="a relabel must name a species chosen from the taxonomic search",
            )

        scientific_name = None
        common_name = None
        snapshot_date = None
        if usage_key is not None:
            resolved = _resolve_usage_key(settings, usage_key)
            if resolved is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"usage key {usage_key} is not in the shipped taxonomic backbone",
                )
            # A synonym is stored as the accepted taxon it resolves to, so the
            # record never accumulates two names for one organism.
            usage_key = resolved["usage_key"]
            scientific_name = resolved["scientific_name"]
            snapshot_date = resolved["snapshot_date"]
            reference = db.get_species_reference(usage_key)
            if reference is not None:
                common_name = reference.get("common_name")

        stored = db.add_correction(
            observation_id,
            verdict=verdict,
            corrector=(request.corrector or "").strip() or _DEFAULT_CORRECTOR,
            detection_id=detection_id,
            modality=modality,
            corrected_scientific_name=scientific_name,
            corrected_common_name=common_name,
            corrected_gbif_usage_key=usage_key,
            gbif_snapshot_date=snapshot_date,
            reason=(request.reason or "").strip() or None,
            # Left unset deliberately. Salience is normalised against k, the size
            # of the detecting model's label universe, and the desktop backend
            # does not have the field detector loaded, so any k it picked would
            # be a different denominator from the one the provisional value used.
            # A number computed that way would not be comparable to the value
            # sitting beside it, and an incomparable number is worse than none.
            # The column is nullable precisely so this can be filled in later by
            # the pass that does know k.
            salience_corrected=None,
        )
        return {"correction": stored}

    # -- audio -----------------------------------------------------------

    @app.get(f"{API_PREFIX}/audio")
    def audio(station_id: str | None = Query(default=None), since: str | None = Query(default=None),
              until: str | None = Query(default=None), species: str | None = Query(default=None),
              model: str | None = Query(default=None),
              limit: int = Query(default=100, ge=1, le=100000), offset: int = Query(default=0, ge=0)):
        sp = species.strip() if species and species.strip() else None
        # Acoustic events only (trigger 'audio'); visual events live on Detections.
        total, rows = _events_page("audio", station_id, since, until, sp, (model or "").strip() or None, limit, offset)
        trust_index = db.event_trust_index()
        out = []
        with _taxon_book() as book:
            ctx = _verification_context()
            for obs in rows:
                item = dict(obs)
                children = db.list_child_detections(obs["id"])
                if _deleted_meanwhile(obs, children):
                    continue
                _attach_identity(book, children)
                _attach_corrections(obs["id"], children)
                item["audio_detections"] = [c for c in children if c.get("modality") == "audio"]
                item["verification"] = db.get_observation_verification(obs["id"])
                item["verification_view"] = _verification_view(obs, item["verification"], children, ctx, book)
                item["correction"] = db.latest_correction(obs["id"])
                item["event_trust"] = _event_trust(obs, children, trust_index)
                out.append(item)
            _describe_identities(book, out, "audio_detections")
        return {"items": out, "total": total, "limit": limit, "offset": offset}

    @app.get(f"{API_PREFIX}/audio/species")
    def audio_species(station_id: str | None = Query(default=None)):
        return db.list_species(station_id=station_id, modality="audio")

    @app.get(f"{API_PREFIX}/audio/models")
    def audio_models(station_id: str | None = Query(default=None)):
        """The sound model versions present on acoustic events, for the Model filter."""
        return _models_present("audio", station_id)

    # -- gps -------------------------------------------------------------

    @app.get(f"{API_PREFIX}/gps")
    def gps(station_id: str | None = Query(default=None), since: str | None = Query(default=None),
            until: str | None = Query(default=None), limit: int = Query(default=500, ge=1, le=5000)):
        rows = db.list_observations(station_id=station_id, since=since, until=until, limit=limit)
        out = []
        for obs in rows:
            if not _has_gps(obs):
                continue
            out.append({
                "observation_id": obs["id"],
                "event_name": obs.get("event_name"),
                "station_id": obs.get("station_id"),
                "first_seen": obs.get("first_seen"),
                "gps_latitude": obs.get("gps_latitude"),
                "gps_longitude": obs.get("gps_longitude"),
                "gps_elevation": obs.get("gps_elevation"),
                "gps_status": obs.get("gps_status"),
                "time_provisional": obs.get("time_provisional"),
            })
        return out

    # -- analytics -------------------------------------------------------

    @app.get(f"{API_PREFIX}/analytics")
    def analytics(station_id=Query(default=None), since=Query(default=None), until=Query(default=None)):
        with _taxon_book() as book:
            return _compute_analytics(db, station_id=station_id, since=since, until=until, book=book)

    # -- brain: models and memory, learning, skills ----------------------

    @app.get(f"{API_PREFIX}/brain/models")
    def brain_models():
        """Every configured model, and whether its file is actually on disk.

        A configured path is a statement of intent, not proof that the file
        arrived. Several models are downloaded or exported by hand after setup, so
        reporting presence separately keeps a path that points at nothing from
        looking like a model that is ready to run.
        """
        stations_models = []
        for station_conf in settings.stations():
            stations_models.append({
                "station_id": station_conf.get("station_id"),
                "station_name": station_conf.get("station_name"),
                "models": station_conf.get("models", {}),
                "deployment": _station_deployment(station_conf),
            })
        desktop_models = settings.raw.get("desktop_models", {})

        # Collected without touching the loaded configuration, so nothing here can
        # write a derived value back into settings.json.
        files: dict = {}

        def _note(path) -> None:
            if not path or not isinstance(path, str) or path in files:
                return
            resolved = Path(path)
            if not resolved.is_absolute():
                resolved = Path(settings.repo_root) / resolved
            present = resolved.is_file()
            files[path] = {
                "present": present,
                "size_bytes": resolved.stat().st_size if present else None,
            }

        def _walk(entry) -> None:
            if isinstance(entry, dict):
                for key, value in entry.items():
                    if key == "path":
                        _note(value)
                    else:
                        _walk(value)

        _walk(desktop_models)
        for item in stations_models:
            _walk(item.get("models", {}))

        return {"desktop_models": desktop_models, "stations": stations_models, "files": files}

    @app.post(f"{API_PREFIX}/models/probe")
    def probe_model(request: ModelProbeRequest):
        """Confirm, at the moment a path is entered, whether its file is present.

        A path typed or pasted into a model field is checked here without waiting
        for a save or a trip elsewhere: the same quote and separator handling the
        save path uses is applied, so a path copied from a Windows dialog resolves
        to the same file, and the file's presence and size are reported so a
        zero-byte or partial download is visible. For an acoustic model the file's
        own audio shape is read and reported separately from any proposed sample
        rate, and when a labels file is given its line count is compared with the
        model's class-head width. No file type is ever required of an acoustic
        model; only visual slots have a fixed runtime format, reported on save.
        """
        raw = request.path
        if not isinstance(raw, str) or not raw.strip():
            return {"path": raw, "present": False, "size_bytes": None, "note": "no path given"}
        resolved_text = _normalise_entered_path(raw)
        resolved = Path(resolved_text)
        if not resolved.is_absolute():
            resolved = Path(settings.repo_root) / resolved
        present = resolved.exists()
        is_file = resolved.is_file()
        size_bytes = resolved.stat().st_size if is_file else None
        result: dict = {
            "path": resolved_text,
            "present": present,
            "is_file": is_file,
            "size_bytes": size_bytes,
        }

        # A visual slot is fixed by the runtime that loads it (a Hailo accelerator
        # reads .hef, the desktop reads .onnx), so the wrong file type is worth
        # flagging at the moment it is entered. Acoustic slots never enforce a
        # type, per the taxon-agnostic rule, so no suffix is checked for them.
        expected = _EXPECTED_MODEL_SUFFIXES.get(request.field or "")
        if expected:
            suffix = resolved.suffix.lower()
            result["expected_suffixes"] = sorted(expected)
            result["suffix_ok"] = (not suffix) or (suffix in expected)

        if (request.kind or "").lower() == "acoustic" and present:
            try:
                from audtheia.pipeline.acoustic import probe_acoustic_model
                proposals = _load_acoustic_shape_proposals(settings)
                probed = probe_acoustic_model(resolved, proposals=proposals)
                result["acoustic"] = probed
                class_count = probed.get("read", {}).get("class_count")
            except Exception as exc:  # noqa: BLE001 - an unprobeable model still reports presence
                result["acoustic"] = {"error": str(exc)}
                class_count = None

            labels_raw = request.labels_path
            if isinstance(labels_raw, str) and labels_raw.strip():
                labels_resolved = Path(_normalise_entered_path(labels_raw))
                if not labels_resolved.is_absolute():
                    labels_resolved = Path(settings.repo_root) / labels_resolved
                labels_present = labels_resolved.is_file()
                label_count = _count_label_lines(labels_resolved) if labels_present else None
                result["labels"] = {
                    "present": labels_present,
                    "count": label_count,
                    "matches_class_count": (
                        None if not (class_count and label_count) else class_count == label_count
                    ),
                }
        return result

    from audtheia.app import model_downloads as _downloads

    _download_jobs = _downloads.DownloadJobs(settings, _persist_settings)

    @app.get(f"{API_PREFIX}/models/downloads")
    def model_downloads():
        """The desktop models offered for download, with progress for any running.

        Each entry says where the model comes from, its licence and citation, its
        recorded size and checksum, whether the file is on this computer, and
        whether its slot is set up.
        """
        items = []
        for key, entry in _downloads.downloadable(Path(settings.repo_root)).items():
            item = _downloads.status_of(settings, key, entry)
            item["job"] = _download_jobs.job(key)
            items.append(item)
        return {"items": items}

    @app.post(f"{API_PREFIX}/models/downloads/{{key}}", status_code=202)
    def model_download_start(key: str):
        """Download one model from its recorded address, check it, and set up its slot.

        A file already in place whose checksum matches is used without
        downloading. The slot is written to this computer's local settings only.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="desktop models are managed on the desktop; this node is not the desktop.")
        try:
            return _download_jobs.start(key)
        except _downloads.DownloadError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    from audtheia.app.bioclip_prepare import PrepareJob as _BioclipPrepare

    _bioclip = _BioclipPrepare(settings, db, _persist_settings)

    @app.get(f"{API_PREFIX}/models/bioclip")
    def bioclip_status():
        """Whether BioCLIP 2 is prepared, whether the image environment it needs is installed, and progress."""
        return _bioclip.status()

    @app.post(f"{API_PREFIX}/models/bioclip/prepare", status_code=202)
    def bioclip_prepare():
        """Prepare BioCLIP 2 in the Train tab's image environment and set it up on this computer.

        Runs in the background; progress is read from GET /models/bioclip, and
        every step is written to prepare.log beside the output.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="desktop models are managed on the desktop; this node is not the desktop.")
        try:
            return _bioclip.start()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get(f"{API_PREFIX}/brain/llm")
    def brain_llm():
        """Show the installed language models, which one is active, and the folder.

        The desktop dream pass and the verification interpreter both run this
        model. Selecting a different one takes effect the next time the station
        starts, since a model is loaded once when the desktop process begins.
        """
        status = _llm_status(settings)
        return {
            "configured": _redact(dict(settings.raw.get("desktop_models", {}).get("llm", {}))),
            "directory": str(_llm_directory(settings)),
            "available": _list_gguf_models(settings),
            "active": _active_llm_name(settings),
            "runtime_available": _llm_runtime_available(),
            "status": status["status"],
            "status_message": status["message"],
            "remedy": status["remedy"],
            "note": "the desktop dream pass and interpretation use this model; a change applies the next time the station starts.",
        }

    @app.post(f"{API_PREFIX}/brain/llm/select")
    def select_llm(request: LlmSelectRequest):
        """Choose which installed GGUF model the desktop uses.

        The selected file is confirmed to be a GGUF model inside the language
        model folder before the choice is saved, so a crafted name cannot point
        the configuration at a file outside it. The path is stored the same way
        the other model paths are, relative to the project when it sits inside it.
        """
        if settings.node_role != "desktop":
            raise HTTPException(
                status_code=403,
                detail="the desktop language model is managed on the desktop; this node is not the desktop.",
            )
        name = (request.name or "").strip()
        if not name:
            raise HTTPException(status_code=422, detail="a model name is required")

        directory = _llm_directory(settings).resolve()
        target = (directory / name).resolve()
        if directory not in target.parents:
            raise HTTPException(status_code=400, detail="the model is outside the language model folder")
        if target.suffix != ".gguf" or not target.is_file():
            raise HTTPException(status_code=404, detail=f"no GGUF model named {name}")

        try:
            stored = str(target.relative_to(Path(settings.repo_root).resolve())).replace("\\", "/")
        except ValueError:
            stored = str(target)
        settings.raw.setdefault("desktop_models", {}).setdefault("llm", {})["path"] = stored
        _persist_settings(settings)
        return brain_llm()

    @app.get(f"{API_PREFIX}/brain/memory")
    def brain_memory(station_id=Query(default=None)):
        baselines = db.list_site_baselines(station_id=station_id)
        return {
            "site_baselines": baselines,
            "baseline_count": len(baselines),
            "note": "the permanent site gist the longitudinal pass builds and authoritative salience reads",
        }

    @app.get(f"{API_PREFIX}/brain/learning")
    def brain_learning(dream_pass_id=Query(default=None), status=Query(default=None)):
        patterns = db.list_patterns(dream_pass_id=dream_pass_id, status=status)
        framed = [_frame_pattern(p, db.list_pattern_observations(p["id"])) for p in patterns]
        return {
            "dream_passes": db.list_dream_passes(),
            "patterns": framed,
            "note": "patterns are candidate hypotheses, each traceable to its supporting events",
        }

    @app.get(f"{API_PREFIX}/brain/retraining/candidates")
    def retraining_candidates(station_id=Query(default=None), confidence_below: float = Query(default=0.45)):
        """How many detections would be exported for retraining, and why."""
        from audtheia.analysis.retraining import candidate_summary

        return candidate_summary(db, station_id=station_id, confidence_below=confidence_below)

    @app.post(f"{API_PREFIX}/brain/retraining/export")
    def retraining_export(request: RetrainingExportRequest):
        """Write a retraining package for one modality and report what it holds.

        Exports are written on the desktop, which is where the record and the
        media live. Nothing leaves the machine; the result is a folder a person
        can open, correct, and feed into training.
        """
        if settings.node_role != "desktop":
            raise HTTPException(
                status_code=403,
                detail="retraining exports are produced on the desktop; this node is not the desktop.",
            )
        from audtheia.analysis.retraining import (
            RetrainingExportError, export_acoustic, export_vision,
        )

        kind = (request.kind or "").strip()
        if kind not in ("vision", "acoustic"):
            raise HTTPException(status_code=422, detail="kind must be 'vision' or 'acoustic'")
        builder = export_vision if kind == "vision" else export_acoustic
        try:
            return builder(
                db, settings,
                station_id=request.station_id,
                confidence_below=request.confidence_below if request.confidence_below is not None else 0.45,
                include_disagreements=True if request.include_disagreements is None else request.include_disagreements,
                include_deferred=True if request.include_deferred is None else request.include_deferred,
                force=bool(request.force),
            )
        except RetrainingExportError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"could not write the export: {exc}") from exc

    # -- Train: datasets built from expert-reviewed events --------------------
    #
    # Everything here reads the record and the stored media; only the build writes,
    # and it writes a new folder under the datasets directory, never into the data
    # folder and never into the database.

    def _require_desktop_for_training():
        if settings.node_role != "desktop":
            raise HTTPException(
                status_code=403,
                detail="training datasets are prepared on the desktop; this node is not the desktop.",
            )

    def _training_required(criteria):
        from audtheia.training import candidates as cand_rules

        if criteria is None:
            return cand_rules.required_criteria(settings.training_config()["dataset"]["default_required_criteria"])
        names = [c for c in (part.strip() for part in criteria.split(",")) if c]
        if names == ["none"]:
            names = []
        return cand_rules.required_criteria(names)

    @app.get(f"{API_PREFIX}/train/status")
    def train_status():
        """What the Train tab needs to start: defaults, engines and datasets already built."""
        from audtheia.training import dataset as dataset_rules

        config = settings.training_config()
        try:
            built = dataset_rules.list_datasets(settings)
        except dataset_rules.DatasetError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "is_desktop": settings.node_role == "desktop",
            "dataset_defaults": config["dataset"],
            "acoustic_engines": settings.training_acoustic_engines(),
            "vision_bases": settings.training_vision_bases(),
            "vision_defaults": dict((config.get("vision") or {}).get("defaults") or {}),
            "acoustic_defaults": dict((config.get("acoustic") or {}).get("defaults") or {}),
            "datasets": built,
        }

    @app.get(f"{API_PREFIX}/train/candidates/summary")
    def train_candidates_summary(
        modality: str = Query(default="vision"),
        station_id=Query(default=None),
        criteria=Query(default=None),
    ):
        """How many events meet each criterion, and every combination of them."""
        from audtheia.training import candidates as cand_rules

        if modality not in ("vision", "audio"):
            raise HTTPException(status_code=422, detail="modality must be 'vision' or 'audio'")
        from audtheia.training import dataset as dataset_rules

        try:
            required = _training_required(criteria)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            resolver = dataset_rules.default_identity_resolver(settings)
        except dataset_rules.DatasetError:
            resolver = None
        try:
            return cand_rules.summarize(db.training_candidates(modality, station_id), required, identity=resolver)
        finally:
            if resolver is not None:
                resolver.close()

    @app.get(f"{API_PREFIX}/train/candidates")
    def train_candidates(
        modality: str = Query(default="vision"),
        station_id=Query(default=None),
        criteria=Query(default=None),
        only_eligible: bool = Query(default=False),
        limit: int = Query(default=200, ge=1, le=5000),
        offset: int = Query(default=0, ge=0),
    ):
        """The events behind the counts, each with the steps still missing."""
        from audtheia.training import candidates as cand_rules

        if modality not in ("vision", "audio"):
            raise HTTPException(status_code=422, detail="modality must be 'vision' or 'audio'")
        try:
            required = _training_required(criteria)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        rows = db.training_candidates(modality, station_id)
        if only_eligible:
            rows = [r for r in rows if cand_rules.is_eligible(r, required)]
        page = rows[offset: offset + limit]
        return {
            "total": len(rows),
            "offset": offset,
            "events": [
                {
                    "observation_id": r["observation_id"],
                    "event_name": r["event_name"],
                    "station_id": r["station_id"],
                    "first_seen": r["first_seen"],
                    "qc_state": r["qc_state"],
                    "criteria": r["criteria"],
                    "label_state": r["label_state"],
                    "eligible": cand_rules.is_eligible(r, required),
                    "missing_steps": r["missing_steps"],
                    "disagreement_resolved": r["disagreement_resolved"],
                    "frame_verdicts": r["frame_verdicts"],
                    "taxa": [
                        {"class_name": t["class_name"], "verdict": t["verdict"], "source": t["source"]}
                        for t in r["taxa"]
                    ],
                }
                for r in page
            ],
        }

    @app.post(f"{API_PREFIX}/train/dataset/preview")
    def train_dataset_preview(request: dict = Body(default={})):
        """Plan a dataset and report exactly what it would hold. Writes nothing to the record."""
        _require_desktop_for_training()
        from audtheia.training import dataset as dataset_rules

        try:
            options = dataset_rules.options_from_request(settings, request)
            plan = dataset_rules.plan_dataset(db, settings, options)
            return dataset_rules.summarize_plan(plan)
        except dataset_rules.DatasetError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"could not read the record or its media: {exc}") from exc

    @app.post(f"{API_PREFIX}/train/dataset/build")
    def train_dataset_build(request: dict = Body(default={})):
        """Write the dataset the preview described, or report that it already exists."""
        _require_desktop_for_training()
        from audtheia.training import dataset as dataset_rules

        try:
            options = dataset_rules.options_from_request(settings, request)
            return dataset_rules.build_dataset(db, settings, options)
        except dataset_rules.DatasetError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"could not write the dataset: {exc}") from exc

    @app.post(f"{API_PREFIX}/train/identity/labels")
    def train_identity_label(request: dict = Body(default={})):
        """Record a person's decision for a label no rule could match to the backbone.

        "map" ties the label to a taxon chosen from the backbone search, so only a key
        the index holds is accepted and the accepted name is stored with it. "keep"
        records that the label is meant to stay its own class, such as a morphotype.
        "clear" removes the decision. The record itself is never changed.
        """
        _require_desktop_for_training()
        from audtheia.training import dataset as dataset_rules
        from audtheia.training import taxon_identity

        label = str(request.get("label") or "").strip()
        action = request.get("action")
        if not label:
            raise HTTPException(status_code=422, detail="a label is required")
        if action not in ("map", "keep", "clear"):
            raise HTTPException(status_code=422, detail="action must be 'map', 'keep' or 'clear'")
        try:
            path = dataset_rules.label_map_path(settings)
            if action == "clear":
                return {"label": label, "removed": taxon_identity.remove_label_entry(path, label)}
            corrector = str(request.get("corrector") or "").strip() or _DEFAULT_CORRECTOR
            if action == "keep":
                return {"label": label, "entry": taxon_identity.save_label_entry(
                    path, label, action="keep", corrector=corrector)}
            usage = str(request.get("gbif_usage_key") or "").strip()
            if not usage:
                raise HTTPException(status_code=422, detail="choose a taxon from the backbone search first")
            resolved = _resolve_usage_key(settings, usage)
            if resolved is None:
                raise HTTPException(status_code=422, detail=(
                    "that backbone key is not in the taxonomic index, so it cannot be used."
                    " Choose a taxon from the search."))
            return {"label": label, "entry": taxon_identity.save_label_entry(
                path, label, action="map", scientific_name=resolved["scientific_name"],
                gbif_usage_key=str(resolved["usage_key"]), corrector=corrector)}
        except (dataset_rules.DatasetError, taxon_identity.IdentityError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"could not write the label map: {exc}") from exc

    @app.get(API_PREFIX + "/train/dataset/{dataset_id}")
    def train_dataset_detail(dataset_id: str):
        """The manifest of a dataset already built, without its per-example list."""
        from audtheia.training import dataset as dataset_rules

        try:
            manifest = dataset_rules.dataset_manifest(settings, dataset_id)
        except dataset_rules.DatasetError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if manifest is None:
            raise HTTPException(status_code=404, detail="no such dataset")
        manifest = dict(manifest)
        items = manifest.pop("items", [])
        manifest["item_count"] = len(items)
        return manifest

    # -- training: hardware, components and runs (desktop only) ------------

    # Shared by the training endpoints. Kept on the application so a test can supply
    # stand-ins for the installer and the process launcher.
    _train_state: dict = {}
    app.state.training = _train_state

    def _train_runs():
        from audtheia.training import runs as run_control

        if "runs" not in _train_state:
            _train_state["runs"] = run_control.RunManager(settings, db)
        return _train_state["runs"]

    def _train_components():
        from audtheia.training import components as comp

        if "components" not in _train_state:
            _train_state["components"] = comp.Components(settings)
        return _train_state["components"]

    def _train_hardware(fresh: bool = False) -> dict:
        """The hardware probe, read at most once a minute unless fresh is asked for."""
        from audtheia.training import hardware

        cached = _train_state.get("hardware")
        if fresh or cached is None or time.monotonic() - cached[0] > 60.0:
            path = settings.training_paths()["models_dir"]
            cached = (time.monotonic(), hardware.probe(path))
            _train_state["hardware"] = cached
        return cached[1]

    def _capture_busy() -> list:
        busy = [sid for sid, job in _CAPTURE_JOBS.items() if job.running()]
        busy += [sid for sid, job in _AUDIO_CAPTURE_JOBS.items() if job.running()]
        return sorted(set(busy))

    def _dataset_for_training(dataset_id: str) -> dict:
        from audtheia.training import dataset as dataset_rules

        manifest = dataset_rules.dataset_manifest(settings, str(dataset_id or ""))
        if manifest is None:
            raise HTTPException(status_code=404, detail="no such dataset; build it in the Dataset view first.")
        path = Path(settings.training_paths()["datasets_dir"]) / manifest["dataset_id"]
        return {"id": manifest["dataset_id"], "signature": manifest["signature"], "path": str(path),
                "modality": manifest.get("modality"), "manifest": manifest}

    def _training_error(exc) -> HTTPException:
        return HTTPException(status_code=getattr(exc, "status", 400), detail=str(exc))

    try:
        if settings.node_role == "desktop":
            _train_runs().refresh_all()
    except Exception:  # noqa: BLE001 - a stale run must never stop the application from starting
        pass

    @app.get(f"{API_PREFIX}/train/model-name")
    def train_model_name(name: str = Query(default="")):
        """Check a model name as it is typed and show the name the next model would get."""
        from audtheia.training import runs as run_control

        try:
            clean = run_control.validate_user_name(name)
        except run_control.RunError as exc:
            return {"valid": False, "message": str(exc), "planned": None}
        version = db.next_model_version(clean)
        return {"valid": True, "message": None, "planned": run_control.planned_model_name(clean, version)}

    @app.get(f"{API_PREFIX}/train/hardware")
    def train_hardware(fresh: bool = Query(default=False)):
        """What this computer has, which PyTorch build suits it, and whether a run could start now."""
        _require_desktop_for_training()
        from audtheia.training import hardware

        hw = _train_hardware(fresh)
        cfg = settings.training_config()
        choice = hardware.choose_torch_index(hw, (cfg.get("install") or {}).get("torch_index_by_vendor") or {})
        limits = (cfg.get("hardware") or {}).get("limits") or {}
        return {
            "hardware": hw,
            "choice": choice,
            "lines": hardware.describe(hw, choice),
            "limits": limits,
            "start_check": hardware.check_limits(hw, limits, starting=True),
            "capture_running": _capture_busy(),
            "capture_contention": (cfg.get("hardware") or {}).get("capture_contention", "warn"),
        }

    @app.get(f"{API_PREFIX}/train/components")
    def train_components_status(engine: str = Query(default="vision_detector")):
        """Whether the training components of an engine are installed, and any install in progress."""
        _require_desktop_for_training()
        from audtheia.training import components as comp

        try:
            status = _train_components().status(engine)
        except comp.ComponentError as exc:
            raise _training_error(exc) from exc
        status["plan_job"] = _job_snapshot(f"train_plan_{engine}")
        return status

    @app.post(f"{API_PREFIX}/train/components/plan", status_code=202)
    def train_components_plan(request: dict = Body(default={})):
        """Work out what Install would download and its real size, in the background. Installs nothing."""
        _require_desktop_for_training()
        from audtheia.training import components as comp

        engine = str(request.get("engine") or "vision_detector")
        try:
            _train_components().environment(engine)
        except comp.ComponentError as exc:
            raise _training_error(exc) from exc
        hw = _train_hardware(fresh=True)

        def _target(update):
            update(message="asking pip what it would download")
            plan = _train_components().plan(engine, hw)
            _train_state[f"plan_{engine}"] = plan
            return plan

        if not _start_background_job(f"train_plan_{engine}", _target):
            raise HTTPException(status_code=409, detail="the download size is already being worked out.")
        return {"started": True, "job": _job_snapshot(f"train_plan_{engine}")}

    @app.post(f"{API_PREFIX}/train/components/install", status_code=202)
    def train_components_install(request: dict = Body(default={})):
        """Install the planned components. Needs confirm true, sent after the person saw the size."""
        _require_desktop_for_training()
        from audtheia.training import components as comp

        engine = str(request.get("engine") or "vision_detector")
        plan = _train_state.get(f"plan_{engine}")
        if plan is None:
            raise HTTPException(status_code=409, detail="work out the download size first, then install.")
        try:
            job = _train_components().start_install(engine, plan, confirmed=request.get("confirm") is True)
        except comp.ComponentError as exc:
            raise _training_error(exc) from exc
        return {"started": True, "job": job}

    @app.get(f"{API_PREFIX}/train/components/log")
    def train_components_log(engine: str = Query(default="vision_detector"), offset: int = Query(default=0)):
        """The install log from a byte offset, for the live view."""
        _require_desktop_for_training()
        from audtheia.training import components as comp

        try:
            path = _train_components().log_path(engine)
        except comp.ComponentError as exc:
            raise _training_error(exc) from exc
        if not path.is_file():
            return {"text": "", "next_offset": 0}
        data = path.read_bytes()
        offset = max(0, min(int(offset), len(data)))
        return {"text": data[offset:].decode("utf-8", errors="replace"), "next_offset": len(data)}

    @app.post(f"{API_PREFIX}/train/components/remove")
    def train_components_remove(request: dict = Body(default={})):
        """Delete the training environment of an engine, and nothing else."""
        _require_desktop_for_training()
        from audtheia.training import components as comp

        engine = str(request.get("engine") or "vision_detector")
        if request.get("confirm") is not True:
            raise HTTPException(status_code=400, detail="removing the training components needs confirm true.")
        try:
            active = _train_runs().active_run()
            return _train_components().remove(engine, run_active=active is not None)
        except comp.ComponentError as exc:
            raise _training_error(exc) from exc

    @app.post(f"{API_PREFIX}/train/estimate", status_code=202)
    def train_estimate(request: dict = Body(default={})):
        """Measure training speed for a size on this computer, then estimate time and disk, in the background."""
        _require_desktop_for_training()
        from audtheia.training import components as comp
        from audtheia.training import hardware
        from audtheia.training import runs as run_control
        from audtheia.training import vision

        dataset = _dataset_for_training(request.get("dataset_id"))
        if dataset["modality"] == "audio":
            return _acoustic_estimate(request, dataset)
        base = str(request.get("base") or "nano")
        mode = str(request.get("mode") or "gentle")
        comps = _train_components()
        if comps.status("vision_detector")["state"] != "ready":
            raise HTTPException(status_code=409, detail="install the training components first.")
        hw = _train_hardware()
        cfg = settings.training_config()
        device = (comps.status("vision_detector")["component"].get("self_test") or {}).get("device", "cpu")
        try:
            run_cfg = vision.build_config(cfg, base_key=base, mode=mode, hw=hw, device=device,
                                          overrides=request.get("overrides") or {})
        except (vision.VisionConfigError, hardware.HardwareError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        totals = (dataset["manifest"].get("totals") or {})
        train_images = int(((totals.get("train") or {}).get("examples")) or 0)
        eval_images = int(((totals.get("validation") or {}).get("examples")) or 0)
        python = str(comp.env_python(comps.env_dir("vision_detector")))

        def _target(update):
            update(message="measuring how fast this computer trains this size")
            res = run_cfg["resources"]
            args = [python, "-m", "audtheia.training.vision", "benchmark", "--size", base, "--device", device,
                    "--threads", str(res["cpu_threads"]), "--micro-batch", str(res["micro_batch"]),
                    "--resolution", str(run_cfg["resolution"])]
            if res["gradient_checkpointing"]:
                args.append("--checkpointing")
            code, out, err = comp.run_capture(args, timeout=900, pythonpath=str(run_control.CODE_ROOT))
            line = next((ln for ln in out.splitlines() if ln.startswith("AUDTHEIA_BENCHMARK ")), None)
            if code != 0 or line is None:
                raise RuntimeError("the speed measurement did not finish: " + " ".join((err or out).split())[-300:])
            bench = json.loads(line.split(" ", 1)[1])
            disk = vision.disk_parts_mb(run_cfg, bench["parameters_mb"])
            est = hardware.estimate_run(train_images=train_images, eval_images=eval_images, epochs=run_cfg["epochs"],
                                        seconds_per_train_image=bench["seconds_per_train_image"],
                                        seconds_per_eval_image=bench["seconds_per_eval_image"],
                                        checkpoint_mb=disk["checkpoint_mb"], checkpoints_kept=disk["checkpoints_kept"],
                                        export_mb=disk["other_mb"])
            limits = (cfg.get("hardware") or {}).get("limits") or {}
            return {"benchmark": bench, "estimate": est,
                    "advice": hardware.start_advice(hw, limits, device=device, estimate=est)}

        if not _start_background_job("train_estimate", _target):
            raise HTTPException(status_code=409, detail="a speed measurement is already running.")
        return {"started": True, "job": _job_snapshot("train_estimate")}

    def _acoustic_run_config(request: dict, dataset: dict, hw: dict, mode: str) -> dict:
        """The sound run configuration for a built sound dataset, with both modes checked."""
        from audtheia.training import acoustic
        from audtheia.training import components as comp
        from audtheia.training import hardware

        engine_key = ((dataset["manifest"].get("options") or {}).get("engine"))
        if not engine_key:
            raise HTTPException(status_code=422, detail="the sound dataset does not record its engine; build it again.")
        comps = _train_components()
        try:
            status = comps.status(acoustic.ENGINE_KEY)
        except comp.ComponentError as exc:
            raise _training_error(exc) from exc
        if status["state"] != "ready":
            raise HTTPException(status_code=409, detail="install the sound training components first.")
        cfg = settings.training_config()
        bases = str(comps.env_dir(acoustic.ENGINE_KEY) / "bases")
        overrides = request.get("overrides") or {}
        try:
            run_cfg = acoustic.build_config(cfg, engine_key=engine_key, mode=mode, hw=hw, overrides=overrides,
                                            bases_dir=bases)
            pair = acoustic.equivalent_modes(cfg, engine_key=engine_key, hw=hw, overrides=overrides)
        except (acoustic.AcousticConfigError, hardware.HardwareError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if pair["differences"]:
            raise HTTPException(status_code=500, detail="the two modes would differ in "
                                + ", ".join(pair["differences"]) + "; the run was not started.")
        return run_cfg

    def _acoustic_estimate(request: dict, dataset: dict) -> dict:
        """The time and disk of a sound run. The speed is measured once the base model is downloaded."""
        from audtheia.training import acoustic
        from audtheia.training import components as comp
        from audtheia.training import hardware
        from audtheia.training import runs as run_control

        mode = str(request.get("mode") or "gentle")
        hw = _train_hardware()
        cfg = settings.training_config()
        run_cfg = _acoustic_run_config(request, dataset, hw, mode)
        totals = (dataset["manifest"].get("totals") or {})
        windows = sum(int(((totals.get(s) or {}).get("examples")) or 0) for s in ("train", "validation", "test"))
        disk_gb = acoustic.disk_mb(run_cfg, windows) / 1024.0
        limits = (cfg.get("hardware") or {}).get("limits") or {}
        python = str(comp.env_python(_train_components().env_dir(acoustic.ENGINE_KEY)))

        def _target(update):
            base = run_cfg["base"]
            if not acoustic.base_ready(run_cfg):
                est = {"hours": None, "disk_gb": disk_gb}
                return {"benchmark": None, "estimate": est, "advice": [], "note": (
                    f"The speed is measured once the {base['label']} base model has been downloaded, "
                    f"{float(base['download_bytes']) / 1e6:.1f} MB, which happens at the start of the first run.")}
            update(message="measuring how fast this computer summarises a window of sound")
            with tempfile.TemporaryDirectory(prefix="audtheia-estimate-") as td:
                cfg_path = Path(td) / "run.json"
                cfg_path.write_text(json.dumps(run_cfg), encoding="utf-8")
                code, out, err = comp.run_capture([python, "-m", "audtheia.training.acoustic", "benchmark",
                                                   "--config", str(cfg_path)], timeout=900,
                                                  pythonpath=str(run_control.CODE_ROOT))
            line = next((ln for ln in out.splitlines() if ln.startswith("AUDTHEIA_BENCHMARK ")), None)
            if code != 0 or line is None:
                raise RuntimeError("the speed measurement did not finish: " + " ".join((err or out).split())[-300:])
            bench = json.loads(line.split(" ", 1)[1])
            est = {"hours": windows * float(bench["seconds_per_window"]) / 3600.0, "disk_gb": disk_gb}
            return {"benchmark": bench, "estimate": est,
                    "advice": hardware.start_advice(hw, limits, device="cpu", estimate=est)}

        if not _start_background_job("train_estimate", _target):
            raise HTTPException(status_code=409, detail="a speed measurement is already running.")
        return {"started": True, "job": _job_snapshot("train_estimate")}

    @app.get(f"{API_PREFIX}/train/estimate")
    def train_estimate_status():
        _require_desktop_for_training()
        return {"job": _job_snapshot("train_estimate")}

    @app.post(f"{API_PREFIX}/train/runs", status_code=201)
    def train_run_start(request: dict = Body(default={})):
        """Start a training run after checking the safety limits."""
        _require_desktop_for_training()
        from audtheia.training import components as comp
        from audtheia.training import hardware
        from audtheia.training import runs as run_control
        from audtheia.training import vision

        dataset = _dataset_for_training(request.get("dataset_id"))
        engine = str(request.get("engine") or ("acoustic_head" if dataset["modality"] == "audio" else "vision_detector"))
        if engine not in ("vision_detector", "acoustic_head"):
            raise HTTPException(status_code=422, detail=f"there is no training engine {engine!r}.")
        if engine == "acoustic_head":
            if dataset["modality"] != "audio":
                raise HTTPException(status_code=422, detail="the sound engine trains on a sound dataset.")
            return _start_acoustic_run(request, dataset)
        if dataset["modality"] not in (None, "vision"):
            raise HTTPException(status_code=422, detail="the vision engine trains on a visual dataset.")
        comps = _train_components()
        status = comps.status(engine)
        if status["state"] != "ready":
            raise HTTPException(status_code=409, detail="install the training components first.")
        device = (status["component"].get("self_test") or {}).get("device", "cpu")
        mode = str(request.get("mode") or "gentle")
        hw = _train_hardware(fresh=True)
        cfg = settings.training_config()
        limits = (cfg.get("hardware") or {}).get("limits") or {}
        verdict = hardware.check_limits(hw, limits, starting=True)
        if not verdict["ok"]:
            raise HTTPException(status_code=409, detail=" ".join(s["message"] for s in verdict["stop"]))
        if _capture_busy() and cfg.get("hardware", {}).get("capture_contention", "warn") == "warn" \
                and request.get("continue_while_capturing") is not True:
            raise HTTPException(status_code=409, detail=(
                "capture is running on this computer. Pause capture while training, or choose Continue anyway."))
        weights_dir = str(comps.env_dir(engine) / "weights")
        try:
            run_cfg = vision.build_config(cfg, base_key=str(request.get("base") or "nano"), mode=mode, hw=hw,
                                          device=device, overrides=request.get("overrides") or {},
                                          start_from=request.get("start_from"), weights_dir=weights_dir)
            pair = vision.equivalent_modes(cfg, base_key=run_cfg["base_model"], hw=hw, device=device,
                                           overrides=request.get("overrides") or {})
            if pair["differences"]:
                raise HTTPException(status_code=500, detail="the two modes would differ in "
                                    + ", ".join(pair["differences"]) + "; the run was not started.")
            row = _train_runs().create(
                user_name=request.get("name"), modality="vision", engine=engine, mode=mode,
                dataset={"path": dataset["path"], "signature": dataset["signature"]},
                base_label=run_cfg["base_label"], config=run_cfg, environment=comps.environment(engine),
                hardware_info={"probe": hw, "device": device},
            )
        except (vision.VisionConfigError, hardware.HardwareError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except run_control.RunError as exc:
            raise _training_error(exc) from exc
        except comp.ComponentError as exc:
            raise _training_error(exc) from exc
        return {"run": row, "warnings": verdict["warnings"]}

    def _start_acoustic_run(request: dict, dataset: dict) -> dict:
        from audtheia.training import acoustic
        from audtheia.training import components as comp
        from audtheia.training import hardware
        from audtheia.training import runs as run_control

        mode = str(request.get("mode") or "gentle")
        hw = _train_hardware(fresh=True)
        cfg = settings.training_config()
        run_cfg = _acoustic_run_config(request, dataset, hw, mode)
        limits = (cfg.get("hardware") or {}).get("limits") or {}
        verdict = hardware.check_limits(hw, limits, starting=True)
        if not verdict["ok"]:
            raise HTTPException(status_code=409, detail=" ".join(s["message"] for s in verdict["stop"]))
        if _capture_busy() and cfg.get("hardware", {}).get("capture_contention", "warn") == "warn" \
                and request.get("continue_while_capturing") is not True:
            raise HTTPException(status_code=409, detail=(
                "capture is running on this computer. Pause capture while training, or choose Continue anyway."))
        comps = _train_components()
        try:
            row = _train_runs().create(
                user_name=request.get("name"), modality="acoustic", engine=acoustic.ENGINE_KEY, mode=mode,
                dataset={"path": dataset["path"], "signature": dataset["signature"]},
                base_label=run_cfg["base_label"], config=run_cfg, environment=comps.environment(acoustic.ENGINE_KEY),
                hardware_info={"probe": hw, "device": "cpu"},
            )
        except run_control.RunError as exc:
            raise _training_error(exc) from exc
        except comp.ComponentError as exc:
            raise _training_error(exc) from exc
        return {"run": row, "warnings": verdict["warnings"]}

    @app.get(f"{API_PREFIX}/train/runs")
    def train_runs_list():
        """Every run, newest first, each brought up to date with its folder."""
        _require_desktop_for_training()
        from audtheia.training import runs as run_control

        manager = _train_runs()
        models = {m["run_id"]: m["name"] for m in db.list_trained_models()}
        out = []
        for row in db.list_training_runs():
            try:
                row = dict(manager.refresh(row["id"]))
                if row["status"] in run_control.ACTIVE:
                    row["live"] = manager.live(row["id"])
                row["files"] = manager.files_view(row, models)
            except run_control.RunError:
                pass
            out.append(row)
        return {"runs": out}

    @app.get(API_PREFIX + "/train/runs/{run_id}")
    def train_run_detail(run_id: str):
        _require_desktop_for_training()
        from audtheia.training import runs as run_control

        try:
            return _train_runs().detail(run_id)
        except run_control.RunError as exc:
            raise _training_error(exc) from exc

    @app.get(API_PREFIX + "/train/runs/{run_id}/log")
    def train_run_log(run_id: str, offset: int = Query(default=0)):
        _require_desktop_for_training()
        from audtheia.training import runs as run_control

        try:
            return _train_runs().read_log(run_id, offset)
        except run_control.RunError as exc:
            raise _training_error(exc) from exc

    # -- results: scoring a finished run against the model in use ---------------

    def _finished_run(run_id: str) -> tuple:
        from audtheia.training import runs as run_control

        manager = _train_runs()
        try:
            detail = manager.detail(run_id)
        except run_control.RunError as exc:
            raise _training_error(exc) from exc
        run = detail["run"]
        if run["status"] != "completed":
            raise HTTPException(status_code=409, detail="results appear once a run has finished.")
        return manager, run, detail["progress"]

    def _public_candidate(row: dict) -> dict:
        return {k: row[k] for k in ("id", "label", "exists", "version")}

    def _results_modality(run: dict) -> str:
        return "vision" if run["modality"] == "vision" else "acoustic"

    @app.get(API_PREFIX + "/train/runs/{run_id}/results")
    def train_run_results(run_id: str):
        """Everything the Results panel shows for one finished run."""
        _require_desktop_for_training()
        from audtheia.training import charts_data, evaluate

        manager, run, progress = _finished_run(run_id)
        run_dir = manager.run_dir(run_id)
        record = evaluate.read_evaluation(run_dir)
        candidates = evaluate.current_candidates(settings, _results_modality(run))
        out = {
            "run": run,
            "job": _job_snapshot("train-evaluate"),
            "candidates": [_public_candidate(c) for c in candidates],
            "evaluated": record is not None,
            "curves": charts_data.training_curve_charts(progress) if progress else [],
            "results": None, "current_results": None, "comparison": None, "examples": None,
            "charts_saved": sorted(p.stem for p in (run_dir / "evaluation" / "png").glob("*.png")),
            "files_removed": manager.removed_info(run_id),
        }
        dataset_dir = settings.resolve_path(run["dataset_dir"])
        manifest_path = dataset_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                split = manifest.get("split") or {}
                out["dataset"] = {"dataset_id": manifest.get("dataset_id"), "split_mode": split.get("mode"),
                                  "seed": split.get("seed"), "untested_classes": split.get("untested_classes") or [],
                                  "class_names": {c.get("class_key"): c.get("class_name")
                                                  for c in manifest.get("classes") or [] if c.get("class_key")},
                                  "test_examples": ((manifest.get("totals") or {}).get("test") or {}).get("examples"),
                                  "identity": manifest.get("identity")}
            except (OSError, ValueError):
                out["dataset"] = None
        if record is None:
            return out
        for key, target in (("challenger", "results"), ("current", "current_results")):
            if record.get(key):
                out[target] = charts_data.results_bundle(record[key])
        out["comparison"] = record.get("comparison")
        out["examples"] = record.get("examples")
        out["evaluation"] = {k: record.get(k) for k in ("kind", "created_at", "scored_with", "current_model",
                                                         "test_images", "test_windows", "note", "box_origin")}
        return out

    @app.post(API_PREFIX + "/train/runs/{run_id}/evaluate", status_code=202)
    def train_run_evaluate(run_id: str, request: dict = Body(default={})):
        """Score a finished run, and the chosen model in use, on the dataset's test split."""
        _require_desktop_for_training()
        from audtheia.training import dataset as dataset_rules, evaluate

        manager, run, _progress = _finished_run(run_id)
        if manager.removed_info(run_id) is not None:
            raise HTTPException(status_code=409, detail=(
                "this run's files were removed, so its model can no longer be scored. The scores saved before are"
                " still shown."))
        modality = _results_modality(run)
        wanted = request.get("current_id")
        current = None
        if wanted:
            matches = [c for c in evaluate.current_candidates(settings, modality) if c["id"] == wanted]
            if not matches:
                raise HTTPException(status_code=422, detail="that model in use is not configured.")
            current = matches[0]
            if not current["exists"]:
                raise HTTPException(status_code=422, detail=f"the model file was not found at {current['path']}.")
        run_dir = manager.run_dir(run_id)
        dataset_dir = settings.resolve_path(run["dataset_dir"])
        config = json.loads(run["config_json"]) if run.get("config_json") else {}
        try:
            totals = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8")).get("totals") or {}
        except (OSError, ValueError):
            totals = {}
        if ((totals.get("test") or {}).get("examples")) == 0:
            raise HTTPException(status_code=422, detail=(
                "the dataset of this run holds no test examples, so there is nothing to score. A species needs at"
                " least three expert-confirmed events before one can be held out for test."))

        def job(update):
            update(run_id=run_id)

            def note(label, done, total):
                update(message=f"Scoring the {label}: {done} of {total}.", progress=(done / total) if total else None)

            resolver = dataset_rules.default_identity_resolver(settings)
            try:
                if modality == "vision":
                    record = evaluate.evaluate_vision(
                        dataset_dir, run_dir / "export" / "model.onnx", current, resolver=resolver, progress=note,
                        options=settings.training_config().get("evaluation"), seed=run.get("seed") or 0)
                else:
                    record = evaluate.evaluate_acoustic(dataset_dir, run_dir / "export", config, current,
                                                        resolver=resolver, settings=settings, progress=note)
            finally:
                resolver.close()
            evaluate.write_evaluation(run_dir, record)
            return {"run_id": run_id}

        if not _start_background_job("train-evaluate", job):
            raise HTTPException(status_code=409, detail="another scoring is already running; wait for it to finish.")
        return {"started": True, "job": _job_snapshot("train-evaluate")}

    @app.post(API_PREFIX + "/train/runs/{run_id}/charts")
    def train_run_charts(run_id: str, request: dict = Body(default={})):
        """Store the chart pictures the browser drew, so the folder holds what the screen showed."""
        _require_desktop_for_training()
        import base64

        from audtheia.training import charts_data

        manager, _run, _progress = _finished_run(run_id)
        charts = request.get("charts")
        if not isinstance(charts, list) or not charts:
            raise HTTPException(status_code=422, detail="send at least one chart.")
        if len(charts) > _CHART_UPLOAD_MAX_COUNT:
            raise HTTPException(status_code=422, detail=f"send at most {_CHART_UPLOAD_MAX_COUNT} charts at once.")
        decoded = []
        for chart in charts:
            if not isinstance(chart, dict):
                raise HTTPException(status_code=422, detail="each chart needs an id and a picture.")
            try:
                chart_id = charts_data._check_chart_id(str(chart.get("id") or ""))
                data = base64.b64decode(str(chart.get("png") or ""), validate=True)
            except (charts_data.ChartsError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=f"a chart could not be read: {exc}") from exc
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise HTTPException(status_code=422, detail="each chart picture must be a PNG.")
            if len(data) > _CHART_UPLOAD_MAX_BYTES:
                raise HTTPException(status_code=422, detail="a chart picture is larger than allowed.")
            decoded.append((chart_id, data))
        folder = manager.run_dir(run_id) / "evaluation" / "png"
        folder.mkdir(parents=True, exist_ok=True)
        for chart_id, data in decoded:
            tmp = folder / f".{chart_id}.tmp"
            tmp.write_bytes(data)
            os.replace(tmp, folder / f"{chart_id}.png")
        return {"saved": [c for c, _ in decoded], "folder": str(folder)}

    @app.get(API_PREFIX + "/train/runs/{run_id}/example")
    def train_run_example(run_id: str, file: str = Query(...)):
        """One test image of a finished run's dataset, for the example predictions."""
        _require_desktop_for_training()
        from fastapi.responses import FileResponse

        _manager, run, _progress = _finished_run(run_id)
        root = (settings.resolve_path(run["dataset_dir"]) / "test").resolve()
        target = (settings.resolve_path(run["dataset_dir"]) / file).resolve()
        if root not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="no such test image.")
        return FileResponse(str(target))

    # -- models: the registry, switching a model on, and sharing ------------------

    def _persist_draft(draft: dict) -> list:
        """Validate and save a configuration draft through the guarded writer, or change nothing."""
        from audtheia.training import deploy

        original = settings.raw
        settings.raw = draft
        try:
            return list(_persist_settings(settings) or [])
        except BackendError as exc:
            settings.raw = original
            raise deploy.DeployError(str(exc)) from exc

    def _model_view(row: dict) -> dict:
        from audtheia.training import registry

        out = dict(row)
        try:
            out["metrics"] = json.loads(row.get("metrics_json") or "{}")
        except ValueError:
            out["metrics"] = {}
        out.pop("metrics_json", None)
        folder = registry.model_folder(settings, row)
        out["folder_exists"] = (folder / row["model_file"]).is_file()
        out["needs_acknowledgement"] = registry.requires_acknowledgement(row.get("license_spdx"))
        return out

    def _slot_views() -> list:
        from audtheia.training import deploy

        views = [deploy.slot_state(settings, db, "desktop_verifier")]
        for station in settings.stations():
            sid = station.get("station_id")
            for slot in ("desktop_screening", "station_acoustic"):
                view = deploy.slot_state(settings, db, slot, sid)
                view["station_name"] = station.get("station_name")
                view["station_kind"] = "pi" if (station.get("provisioning") or {}).get("host") else "desktop"
                views.append(view)
        return views

    @app.get(f"{API_PREFIX}/train/models")
    def train_models():
        """The registry, the slots a model can be switched on in, and the finished runs not yet added."""
        _require_desktop_for_training()
        from audtheia.training import deploy

        models = [_model_view(m) for m in db.list_trained_models()]
        registered = {m["run_id"] for m in models}
        manager = _train_runs()
        runs = [r for r in db.list_training_runs(status="completed")
                if r["id"] not in registered and manager.removed_info(r["id"]) is None]
        return {"models": models, "slots": _slot_views(), "unregistered_runs": runs,
                "acknowledgement": deploy.ACKNOWLEDGEMENT}

    @app.post(API_PREFIX + "/train/runs/{run_id}/register", status_code=201)
    def train_run_register(run_id: str, request: dict = Body(default={})):
        """Add a finished run to the registry as the next version of its name."""
        _require_desktop_for_training()
        from audtheia.training import registry
        from audtheia.training import runs as run_control

        try:
            removed = _train_runs().removed_info(run_id)
        except run_control.RunError as exc:
            raise _training_error(exc) from exc
        if removed is not None:
            raise HTTPException(status_code=409, detail="this run's files were removed, so it cannot be added as a model.")
        try:
            row = registry.register_run(settings, db, run_id,
                                        created_by=str(request.get("created_by") or "").strip() or _DEFAULT_CORRECTOR)
        except registry.RegistryError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"model": _model_view(row)}

    _MODEL_SWITCH_NOTE = (
        "Capture on this computer uses it the next time that station's capture is started, and the desktop"
        " verification model is used the next time verification runs. A capture already running keeps the model"
        " it started with, so no event is split between two models. A field station uses it after the change is"
        " sent and the station restarts.")

    @app.post(API_PREFIX + "/train/models/{model_id}/activate")
    def train_model_activate(model_id: str, request: dict = Body(default={})):
        """Switch a model on in one slot.

        The running application holds the new setting at once. Capture uses it the
        next time a station's capture is started, so a capture already running is
        never switched mid-event; a field station uses it after it restarts.
        """
        _require_desktop_for_training()
        from audtheia.training import deploy

        try:
            row = deploy.activate(settings, db, model_id, str(request.get("slot") or ""),
                                  station_id=request.get("station_id") or None,
                                  acknowledgement=request.get("acknowledgement"),
                                  activated_by=str(request.get("activated_by") or "").strip() or _DEFAULT_CORRECTOR,
                                  persist=_persist_draft)
        except deploy.DeployError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        return {"activation": row, "slots": _slot_views(),
                "note": "Saved. " + _MODEL_SWITCH_NOTE}

    @app.post(f"{API_PREFIX}/train/slots/revert")
    def train_slot_revert(request: dict = Body(default={})):
        """Put a slot back exactly as it was before the model now in it was switched on."""
        _require_desktop_for_training()
        from audtheia.training import deploy

        try:
            row = deploy.revert(settings, db, str(request.get("slot") or ""), station_id=request.get("station_id") or None,
                                activated_by=str(request.get("activated_by") or "").strip() or _DEFAULT_CORRECTOR,
                                persist=_persist_draft)
        except deploy.DeployError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        return {"activation": row, "slots": _slot_views()}

    @app.post(API_PREFIX + "/train/models/{model_id}/package", status_code=201)
    def train_model_package(model_id: str, request: dict = Body(default={})):
        """Zip a model's folder for sharing. Nothing is uploaded."""
        _require_desktop_for_training()
        from audtheia.training import sharing

        model = db.get_trained_model(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail="there is no model with that identifier.")
        try:
            return sharing.package_model(settings, model, acknowledgement=request.get("acknowledgement"))
        except sharing.SharingError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    @app.post(API_PREFIX + "/train/dataset/{dataset_id}/export/{layout}", status_code=201)
    def train_dataset_export(dataset_id: str, layout: str):
        """Zip one layout of a built dataset for sharing. Nothing is uploaded."""
        _require_desktop_for_training()
        from audtheia.training import dataset as dataset_rules, sharing

        if not re.fullmatch(r"(vision|audio)-[0-9a-f]{16}", dataset_id or ""):
            raise HTTPException(status_code=404, detail="that dataset was not found.")
        try:
            return sharing.export_dataset(settings, dataset_rules._datasets_root(settings) / dataset_id, layout)
        except sharing.SharingError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        except dataset_rules.DatasetError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get(API_PREFIX + "/train/packages/{name}")
    def train_package_download(name: str):
        """Download a package made on this computer."""
        _require_desktop_for_training()
        from fastapi.responses import FileResponse
        from audtheia.training import sharing

        root = sharing.packages_dir(settings).resolve()
        target = (root / name).resolve()
        if target.parent != root or target.suffix != ".zip" or not target.is_file():
            raise HTTPException(status_code=404, detail="no such package.")
        return FileResponse(str(target), filename=target.name, media_type="application/zip")

    @app.post(API_PREFIX + "/train/runs/{run_id}/{action}")
    def train_run_action(run_id: str, action: str):
        """Pause, resume or cancel a run, or remove the files of one that ended without becoming a model."""
        _require_desktop_for_training()
        from audtheia.training import runs as run_control

        manager = _train_runs()
        handlers = {"pause": manager.pause, "resume": manager.resume, "cancel": manager.cancel}
        if action not in handlers and action != "remove-files":
            raise HTTPException(status_code=404, detail="the action is pause, resume, cancel or remove-files.")
        try:
            if action == "remove-files":
                job = _job_snapshot("train-evaluate")
                if job.get("status") == "running" and job.get("run_id") == run_id:
                    raise HTTPException(status_code=409, detail="this run is being scored; remove its files afterwards.")
                return manager.remove_files(run_id)
            return {"run": handlers[action](run_id)}
        except run_control.RunError as exc:
            raise _training_error(exc) from exc

    @app.get(f"{API_PREFIX}/brain/audit")
    def brain_audit(station_id=Query(default=None), since=Query(default=None), until=Query(default=None)):
        """Evidence of how the system behaved, derived from the stored record."""
        with _taxon_book() as book:
            return _compute_audit(db, station_id=station_id, since=since, until=until, book=book)

    @app.get(f"{API_PREFIX}/brain/model-trust")
    def brain_model_trust():
        """Per-species model accuracy and per-model rollups, an inferred layer.

        A read-only sibling to the audit endpoint for callers that want only the
        model-trust snapshot: the per-species accuracy table sorted with the
        fine-tuning targets first, the micro and macro rollups per model, and the
        confusion counts, each keyed to a model version and tagged inference. With
        no expert reviews it returns an explicit empty-with-reason shape, not a
        table of zeros. Nothing here is written or alters a measurement. Species
        are counted one identity per species, with the raw labels kept on each row.
        """
        with _taxon_book() as book:
            return _trust_by_identity(db, book)

    @app.get(f"{API_PREFIX}/brain/skills")
    def brain_skills(tier=Query(default=None)):
        # Attach how many events each field skill has flagged, counted from the
        # stored flags, so the panel can show a saved skill's real effect rather
        # than only its definition.
        skills = db.list_skills(tier=tier)
        counts = db.count_skill_flags_by_skill()
        for skill in skills:
            skill["flagged_events"] = int(counts.get(skill.get("id"), 0))
        return skills

    def _require_desktop_author():
        """Refuse a skill write anywhere but the desktop.

        Skills are authored on the desktop and pushed down to a station on
        connect; a station never originates one. Guarding the write path to the
        desktop keeps that ownership rule true no matter which node happens to be
        serving the interface.
        """
        if settings.node_role != "desktop":
            raise HTTPException(
                status_code=403,
                detail="skills are authored on the desktop and synced to stations; "
                       "this node is not the desktop.",
            )

    def _clean_skill_request(request) -> dict:
        """Validate and normalize an authored skill, or reject it with a reason.

        A skill is four short pieces of text a person writes: a title, a trigger
        that says when it applies, an instruction that says what to do, and a type
        that decides which tier runs it. Each text field must be present and
        non-empty once trimmed, and within its length bound; the type must be one
        of the two the storage layer accepts. The type is what enforces the
        measured-versus-inferred firewall, so it is checked here rather than left
        to fail deeper in.
        """
        def _text(field_value, name, max_len):
            if not isinstance(field_value, str) or not field_value.strip():
                raise HTTPException(status_code=422, detail=f"skill {name} is required")
            trimmed = field_value.strip()
            if len(trimmed) > max_len:
                raise HTTPException(
                    status_code=422,
                    detail=f"skill {name} is longer than the {max_len}-character limit",
                )
            return trimmed

        tier = request.tier
        if tier not in SKILL_TIERS:
            raise HTTPException(
                status_code=422,
                detail=f"skill type must be one of: {', '.join(SKILL_TIERS)}",
            )
        return {
            "title": _text(request.title, "title", _SKILL_TITLE_MAX),
            "trigger_condition": _text(request.trigger_condition, "trigger", _SKILL_TEXT_MAX),
            "instruction": _text(request.instruction, "instruction", _SKILL_TEXT_MAX),
            "tier": tier,
            "condition": _clean_skill_condition(request.condition, tier),
        }

    def _clean_skill_condition(raw, tier) -> Optional[str]:
        """Validate a skill's checkable condition, or refuse it with a reason.

        The condition is what makes a field skill actually run, so it is checked
        against the same narrow vocabulary the field engine compiles, here at the
        door rather than silently failing later. An interpretive skill cannot
        carry one: it does not run at the field tier, so a condition on it would
        be a promise nothing keeps.
        """
        from audtheia.analysis.observation import parse_condition

        if raw in (None, "", {}):
            return None
        if tier != "deterministic_flag":
            raise HTTPException(
                status_code=422,
                detail="only a field skill can carry a checkable condition; an interpretive skill runs on the desktop",
            )
        if not isinstance(raw, dict):
            raise HTTPException(status_code=422, detail="a skill condition must be an object")
        spec = parse_condition(raw)
        if spec is None:
            raise HTTPException(
                status_code=422,
                detail=("this condition cannot be checked against a measured value. It needs a "
                        "source, a field, a comparison, and a number the record actually holds"),
            )
        return json.dumps(spec)

    @app.post(f"{API_PREFIX}/brain/skills", status_code=201)
    def create_skill(request: SkillRequest):
        """Author a new skill.

        The skill is written to the desktop's authoritative store; it reaches a
        station on the next connect through the existing settings-and-skills push,
        which this endpoint does not need to trigger.
        """
        from audtheia.storage.database import Skill, new_id, utc_now_iso

        _require_desktop_author()
        fields = _clean_skill_request(request)
        now = utc_now_iso()
        skill = Skill(
            id=new_id(),
            title=fields["title"],
            trigger_condition=fields["trigger_condition"],
            instruction=fields["instruction"],
            tier=fields["tier"],
            condition=fields["condition"],
            created_at=now,
            updated_at=now,
        )
        db.upsert_skill(skill)
        return db.get_skill(skill.id)

    @app.put(f"{API_PREFIX}/brain/skills/{{skill_id}}")
    def update_skill(skill_id, request: SkillRequest):
        """Edit an existing skill, keeping its identity and creation time."""
        from audtheia.storage.database import Skill

        _require_desktop_author()
        existing = db.get_skill(skill_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"no skill with id {skill_id}")
        fields = _clean_skill_request(request)
        skill = Skill(
            id=skill_id,
            title=fields["title"],
            trigger_condition=fields["trigger_condition"],
            instruction=fields["instruction"],
            tier=fields["tier"],
            condition=fields["condition"],
            created_at=existing["created_at"],
            updated_at=_utc_now_iso(),
        )
        db.upsert_skill(skill)
        return db.get_skill(skill_id)

    @app.delete(f"{API_PREFIX}/brain/skills/{{skill_id}}")
    def delete_skill(skill_id):
        """Remove a skill from the desktop store."""
        _require_desktop_author()
        existing = db.get_skill(skill_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"no skill with id {skill_id}")
        db.delete_skill(skill_id)
        return {"status": "deleted", "id": skill_id}

    @app.post(f"{API_PREFIX}/brain/skills/apply")
    def apply_skills(station_id: Optional[str] = Query(default=None)):
        """Apply the current field skills to existing records, now.

        New captures run field skills during quality control, but a record
        finalized before a skill existed is never revisited by it. This walks
        the record and re-evaluates every deterministic-flag skill over each
        event, recording any flag that now fires and clearing any that no longer
        does. It never alters a measured record or its quality-control decision.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="processing runs on the desktop; this node is not the desktop.")
        from audtheia.app.orchestrator import DesktopStation

        scanned = 0
        flags = 0
        stations = _station_ids_for(station_id)
        try:
            for sid in stations:
                # Skills and quality control use no model, so nothing is loaded for them.
                result = DesktopStation.build_capture(settings, station_id=sid).apply_skills()
                scanned += result["scanned"]
                flags += result["flags"]
        except Exception as exc:  # noqa: BLE001 - reported as a clear client error
            raise HTTPException(status_code=422, detail=f"could not apply skills: {exc}") from exc
        note = (f"scanned {scanned} record(s); {flags} skill flag(s) now stand on the record"
                if scanned else "no records to scan yet")
        return {"ran": True, "scanned": scanned, "flags": flags, "stations": len(stations), "note": note}

    # -- dream pass status and controls ----------------------------------

    @app.get(f"{API_PREFIX}/dream/status")
    def dream_status():
        passes = db.list_dream_passes()
        active = next((p for p in passes if p.get("status") == "running"), None)
        return {"passes": passes, "active": active}

    @app.post(f"{API_PREFIX}/dream/{{dream_pass_id}}/pause")
    def dream_pause(dream_pass_id):
        return _set_dream_status(dream_pass_id, "paused")

    @app.post(f"{API_PREFIX}/dream/{{dream_pass_id}}/resume")
    def dream_resume(dream_pass_id):
        return _set_dream_status(dream_pass_id, "running")

    def _set_dream_status(dream_pass_id, new_status):
        current = db.get_dream_pass(dream_pass_id)
        if current is None:
            raise HTTPException(status_code=404, detail=f"no dream pass with id {dream_pass_id}")
        # Pausing and resuming set the cooperative signal the pass itself reads
        # between cycles; a finished or errored pass is not a valid target.
        if current.get("status") in ("complete", "error"):
            raise HTTPException(
                status_code=409,
                detail=f"dream pass is {current.get('status')} and cannot be {new_status}",
            )
        db.update_dream_pass(dream_pass_id, status=new_status)
        return db.get_dream_pass(dream_pass_id)

    # -- reports: list existing, and produce a new one in the background --

    @app.get(f"{API_PREFIX}/reports")
    def reports():
        reports_dir = Path(settings.path("reports_dir"))
        formats = settings.raw["schedules"]["reports"]["formats"]
        return {"reports_dir": str(reports_dir), "configured_formats": formats, "bundles": _list_report_bundles(reports_dir)}

    @app.post(f"{API_PREFIX}/reports", status_code=202)
    def create_report(request: ReportRequest, background: BackgroundTasks):
        from audtheia.reports.generate import generate_report

        stamp = _utc_now_iso()

        def _job():
            generate_report(
                settings, db,
                station_id=request.station_id, start=request.start, end=request.end,
                formats=request.formats, generated_at=stamp,
            )

        background.add_task(_job)
        return {
            "status": "scheduled",
            "generated_at": stamp,
            "scope": {"station_id": request.station_id, "start": request.start, "end": request.end},
            "formats": request.formats or settings.raw["schedules"]["reports"]["formats"],
            "note": "generation runs in the background; poll GET /api/reports for the new bundle",
        }

    @app.get(f"{API_PREFIX}/reports/file")
    def report_file(path: str = Query(...)):
        """Return one file from inside the reports directory.

        The requested path is resolved and confirmed to sit within the reports
        directory before anything is read, so a crafted path cannot escape it.
        """
        reports_dir = Path(settings.path("reports_dir")).resolve()
        target = (reports_dir / path).resolve()
        if reports_dir not in target.parents and target != reports_dir:
            raise HTTPException(status_code=400, detail="path is outside the reports directory")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="no such report file")
        return FileResponse(str(target))

    @app.delete(f"{API_PREFIX}/reports/{{bundle}}")
    def delete_report(bundle: str):
        """Delete one generated report bundle and everything inside it.

        Only a single bundle directly under the reports directory can be removed:
        the name is resolved and confirmed to be an immediate child of the reports
        directory, so a crafted name cannot escape it or reach any other part of
        the disk. Nothing outside the reports directory is ever touched, and the
        record, the database, and the captured media are never involved.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="reports are managed on the desktop; this node is not the desktop.")
        reports_dir = Path(settings.path("reports_dir")).resolve()
        target = (reports_dir / bundle).resolve()
        # The target must be an immediate child of the reports directory: its
        # parent is exactly the reports directory, and it is not the directory
        # itself. This refuses '..', nested paths, and the reports root.
        if target.parent != reports_dir or target == reports_dir:
            raise HTTPException(status_code=400, detail="a report name must name one bundle in the reports folder")
        if not target.is_dir():
            raise HTTPException(status_code=404, detail=f"no report bundle named {bundle}")
        import shutil
        try:
            shutil.rmtree(target)
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"could not delete the report: {exc}") from exc
        return {"status": "deleted", "bundle": bundle}

    # -- on-demand processing: run the longitudinal pass, quality control,
    # verification, and reports now, rather than waiting for the capture-time
    # scheduler. The scheduler only advances while capture is running and counts
    # elapsed capture-thread time, so a desktop that captures in bursts never
    # reaches a weekly cadence; these controls let a person exercise each stage
    # directly and see what it did.

    def _station_ids_for(station_id):
        """The station ids a run-now control should act on.

        A named station acts on that station alone; no station named acts on every
        configured station, so a control offered while viewing all stations does
        what the reader sees. An unknown id is refused rather than silently doing
        nothing.
        """
        if station_id:
            _require_station(station_id)
            return [station_id]
        return [s.get("station_id") for s in settings.stations() if s.get("station_id")]

    @app.post(f"{API_PREFIX}/qc/run")
    def qc_run(station_id: Optional[str] = Query(default=None)):
        """Finalize every observation still awaiting quality control, now."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="processing runs on the desktop; this node is not the desktop.")
        from audtheia.app.orchestrator import DesktopStation

        finalized = 0
        stations = _station_ids_for(station_id)
        try:
            for sid in stations:
                # Quality control uses no model, so nothing is loaded for it.
                finalized += DesktopStation.build_capture(settings, station_id=sid).qc_pending()
        except Exception as exc:  # noqa: BLE001 - reported as a clear client error
            raise HTTPException(status_code=422, detail=f"could not run quality control: {exc}") from exc
        return {
            "ran": True, "finalized": finalized, "stations": len(stations),
            "note": ("finalized every record still awaiting quality control"
                     if finalized else "no record was awaiting quality control"),
        }

    @app.post(f"{API_PREFIX}/verify/run")
    def verify_run(station_id: Optional[str] = Query(default=None)):
        """Re-score and gate every eligible observation not yet verified, now."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="processing runs on the desktop; this node is not the desktop.")
        from audtheia.app.orchestrator import DesktopStation

        from audtheia.analysis.verify import ELIGIBLE_QC_STATES

        verified = 0
        stations = _station_ids_for(station_id)
        # Only stations with an event waiting are built, and they share the
        # models they load, so a run never loads the verification model from
        # disk for a station with nothing to verify, nor twice in one run.
        waiting = set()
        for sid in stations:
            for obs in db.list_observations(station_id=sid):
                if obs.get("qc_state") in ELIGIBLE_QC_STATES and db.get_observation_verification(obs["id"]) is None:
                    waiting.add(sid)
                    break
        shared: dict = {}
        try:
            for sid in stations:
                if sid not in waiting:
                    continue
                verified += DesktopStation.build(settings, station_id=sid, shared=shared).verify_pending()
        except Exception as exc:  # noqa: BLE001 - reported as a clear client error
            raise HTTPException(status_code=422, detail=f"could not run verification: {exc}") from exc
        # The desktop verifier is a single installation-wide model, so it gives a
        # meaningful verdict only for stations studying its target group; running
        # it over records it was not trained for is why a per-station verifier is
        # tracked but not built yet. That is stated so a zero here is read as scope,
        # not failure.
        note = (f"re-scored and gated {verified} eligible observation(s)" if verified
                else "no eligible observation was awaiting verification, or none fell in the desktop verifier's target group")
        return {"ran": True, "verified": verified, "stations": len(stations), "note": note}

    def _disagreement_now_resolved(obs, verification, book) -> bool:
        """Whether a recorded disagreement no longer stands.

        True for an event the second model did not verify because its call could
        not be matched to the field call, when the two now resolve to the same
        taxon. That happens when the field label was not yet matched to a species
        at verification time, such as a screening model's own class name mapped
        later in Species profiles. Re-verifying such an event lets the verifier
        compare the two again; the stored verdict is never changed by reading it.
        """
        c = _verdicts.classify(obs, verification)
        if c["state"] != "not_verified" or c["reason"] not in ("disagrees", "no_field_call"):
            return False
        audio = str(obs.get("trigger_source")) == "audio"
        field = _verdicts._field_identity(db.list_child_detections(obs["id"]), book, audio)
        v = verification or {}
        if not (v.get("rfdetr_scientific_name") or v.get("rfdetr_gbif_usage_key")):
            return False
        ver = book.identify_label(v.get("rfdetr_scientific_name"), v.get("rfdetr_gbif_usage_key"))
        return bool(field and ver and str(field.get("key")).lower() == str(ver.get("key")).lower())

    @app.get(f"{API_PREFIX}/verify/status")
    def verify_status(station_id: Optional[str] = Query(default=None)):
        """Whether a desktop verification model is configured, and how many events no model checked.

        not_run counts events with frames whose stored verdict was recorded while no
        verification model was configured; pending counts events with frames that
        have no verdict yet. Both can be verified with Re-verify once a model is set.
        """
        ctx = _verification_context()
        counts = {"not_run": 0, "pending": 0, "not_verified": 0, "verified": 0}
        sound = {"gate_only": 0, "pending": 0, "not_verified": 0, "verified": 0, "no_clip": 0}
        now_resolved = 0
        with _taxon_book() as book:
            for obs in db.list_observations(station_id=station_id):
                verification = db.get_observation_verification(obs["id"])
                if _disagreement_now_resolved(obs, verification, book):
                    now_resolved += 1
        for obs in db.list_observations(station_id=station_id):
            c = _verdicts.classify(obs, db.get_observation_verification(obs["id"]))
            if str(obs.get("trigger_source")) == "audio":
                # A sound event that took the gate, or has no verdict yet, has not
                # been checked by a second sound model. One with no stored clip
                # never can be, so it is counted apart rather than offered.
                key = ("gate_only" if c["state"] in ("cleared", "not_cleared") else c["state"])
                if key == "gate_only" and not obs.get("audio_clip_path"):
                    key = "no_clip"
                if key in sound:
                    sound[key] += 1
                continue
            if c["state"] in counts:
                counts[c["state"]] += 1
        return {"verifier_configured": bool(ctx.get("verifier_configured")),
                "verifier_version": ctx.get("verifier_version"), "visual": counts,
                "acoustic_verifier_configured": bool(ctx.get("acoustic_verifier_configured")),
                "acoustic_verifier_version": ctx.get("acoustic_verifier_version"), "audio": sound,
                "now_resolved": now_resolved, "floors": ctx.get("floors")}

    @app.post(f"{API_PREFIX}/verify/rerun")
    def verify_rerun(request: dict = Body(default={})):
        """Re-verify events, replacing their earlier verdicts.

        scope "not_run" (the default) re-verifies the events no second model
        checked: visual events with no real verdict, and, when a sound verification
        model is configured, sound events that took only the confidence gate.
        scope "now_resolved" re-verifies the events recorded as disagreeing whose
        field call and verifier call now resolve to the same taxon, as after a
        screening label is mapped to a species. scope "ids" re-verifies the
        observation_ids given. It uses the
        verification engine's force path: the new verdict replaces the old one in
        the desktop-owned verification table, and the station-owned observation row
        is never touched. Refused when no verification model is configured, because
        a second model is what re-verifying adds.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="processing runs on the desktop; this node is not the desktop.")
        from audtheia.app.orchestrator import DesktopStation

        scope = str(request.get("scope") or "not_run")
        station_id = request.get("station_id") or None
        if scope == "ids":
            wanted = [str(i) for i in (request.get("observation_ids") or []) if i]
            if not wanted:
                raise HTTPException(status_code=422, detail="give the observation_ids to re-verify")
        elif scope in ("not_run", "now_resolved"):
            wanted = []
        else:
            raise HTTPException(status_code=422, detail="scope must be 'not_run', 'now_resolved' or 'ids'")
        resolved_ids: set = set()
        if scope == "now_resolved":
            with _taxon_book() as book:
                for obs in db.list_observations(station_id=station_id):
                    if _disagreement_now_resolved(obs, db.get_observation_verification(obs["id"]), book):
                        resolved_ids.add(obs["id"])

        ctx = _verification_context()
        visual_ready = bool(ctx.get("verifier_configured"))
        sound_ready = bool(ctx.get("acoustic_verifier_configured"))
        groups: dict = {}
        for obs in db.list_observations(station_id=station_id):
            audio = str(obs.get("trigger_source")) == "audio"
            # A sound event is a candidate only once a sound model is configured. A
            # visual event is left alone while only a sound model is configured;
            # with no model at all it is still counted, so the refusal is honest.
            if (audio and not sound_ready) or (not audio and not visual_ready and sound_ready):
                continue
            if scope == "ids":
                if obs["id"] not in wanted:
                    continue
            elif scope == "now_resolved":
                if obs["id"] not in resolved_ids:
                    continue
            else:
                state = _verdicts.classify(obs, db.get_observation_verification(obs["id"]))["state"]
                # Events no second model checked: a visual stand-in verdict, or a
                # sound event that only took the confidence gate and has a clip a
                # second model can listen to.
                if state not in (("cleared", "not_cleared") if audio else ("not_run",)):
                    continue
                if audio and not obs.get("audio_clip_path"):
                    continue
            groups.setdefault(obs["station_id"], []).append(obs["id"])

        no_model = (
            "no desktop verification model is configured, so there is no second model to check the "
            "events with. Set one in Brain, Models and Memory, then re-verify.")
        if groups and not (visual_ready or sound_ready):
            raise HTTPException(status_code=409, detail=no_model)
        totals = {"verified": 0, "unverified": 0, "skipped": 0}
        shared: dict = {}
        for sid, ids in groups.items():
            try:
                station = DesktopStation.build(settings, station_id=sid, shared=shared)
            except Exception as exc:  # noqa: BLE001 - reported as a clear client error
                raise HTTPException(status_code=422, detail=f"could not prepare verification: {exc}") from exc
            if not (station.verifier_configured or station.acoustic_verifier_configured):
                raise HTTPException(status_code=409, detail=no_model)
            result = station.reverify(ids)
            for key in totals:
                totals[key] += int(result.get(key, 0))
        events = sum(len(v) for v in groups.values())
        # Said per check, so an event that could only take the confidence floor is
        # never counted as verified by a second model.
        by_check = {"verified": 0, "not_verified": 0, "cleared": 0, "not_cleared": 0, "other": 0}
        for ids in groups.values():
            for oid in ids:
                obs = db.get_observation(oid)
                state = _verdicts.classify(obs, db.get_observation_verification(oid))["state"] if obs else "other"
                by_check[state if state in by_check else "other"] += 1
        parts = []
        if by_check["verified"] or by_check["not_verified"]:
            parts.append(f"{by_check['verified']} verified and {by_check['not_verified']} not verified by a second model")
        if by_check["cleared"] or by_check["not_cleared"]:
            parts.append(f"{by_check['cleared'] + by_check['not_cleared']} could only take the confidence floor")
        if by_check["other"]:
            parts.append(f"{by_check['other']} not checked")
        return {"ran": True, "events": events, **totals, "by_check": by_check,
                "note": (f"re-verified {events} event(s): " + "; ".join(parts)
                         if events else "no event matched, so nothing was re-verified")}

    @app.post(f"{API_PREFIX}/dream/run")
    def dream_run(station_id: Optional[str] = Query(default=None)):
        """Run one longitudinal (dream) pass over the verified record, now."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="the longitudinal pass runs on the desktop; this node is not the desktop.")
        active = next((p for p in db.list_dream_passes() if p.get("status") == "running"), None)
        if active:
            raise HTTPException(status_code=409, detail="a longitudinal pass is already running; let it finish or pause it first.")
        from audtheia.app.orchestrator import DesktopStation

        # The pass reads the whole verified record, so it is built against one
        # station only to wire the engine; its scope is the record, not that
        # station. A configured station id is used when present so the build is
        # deterministic even before any capture source is set.
        stations = _station_ids_for(station_id)
        if not stations:
            raise HTTPException(status_code=422, detail="configure a station first; the longitudinal pass needs the record a station produces.")
        try:
            # The pass narrates with the language model and verifies nothing, so the
            # verification models are not loaded for it.
            result = DesktopStation.build(settings, station_id=stations[0], verifiers=False).dream_once()
        except Exception as exc:  # noqa: BLE001 - reported as a clear client error
            raise HTTPException(status_code=422, detail=f"could not run the longitudinal pass: {exc}") from exc
        narration = bool(_active_llm_name(settings))
        note = "candidate patterns are hypotheses tagged 'dream', never findings"
        if not narration:
            note += "; the desktop language model is unavailable, so this pass ran its structural half only, with no narration"

        # When a pass emits no patterns, explain why from the record itself, so a
        # zero reads as "not enough evidence yet" rather than "broken". Every
        # figure here is counted, never asserted: the verified count is the exact
        # generative gate the pass applies, and the thresholds are the floors it
        # measured each candidate against.
        diagnostics = None
        if result.patterns_emitted == 0:
            verified_count = len(db.list_pass_eligible_observation_ids())
            total_events = db.count_observations()
            dream_thresholds = settings.thresholds_config()["dream"]
            if total_events == 0:
                reason = ("No events in the record yet, so the pass had nothing to reason over. "
                          "A pattern is proposed only once confirmed events have been captured.")
            elif verified_count == 0:
                reason = (f"None of your {total_events} event(s) are confirmed yet. The pass builds "
                          "its baseline from the whole record but proposes a pattern only from events "
                          "the desktop verifier cleared or an expert confirmed, so verify or expertly "
                          "identify some events in Detections, then run the pass again.")
            else:
                reason = (f"{verified_count} confirmed event(s) in the record (desktop-verified or "
                          f"expert-identified). A candidate needs at "
                          f"least {dream_thresholds['min_events_for_correlation']} events for a "
                          f"correlation, {dream_thresholds['min_events_for_co_occurrence']} for a "
                          f"co-occurrence, or {dream_thresholds['min_periods_for_trend']} periods for "
                          f"a trend, and must clear an effect-size floor of "
                          f"{dream_thresholds['min_abs_effect']} and a p-value ceiling of "
                          f"{dream_thresholds['max_p_value']}. With this much evidence a zero means "
                          "not enough evidence yet, not a fault.")
            diagnostics = {
                "verified_count": verified_count,
                "total_events": total_events,
                "reason": reason,
            }

        return {
            "ran": True,
            "dream_pass_id": result.dream_pass_id,
            "status": result.status,
            "cycles_completed": result.cycles_completed,
            "observations_consolidated": result.observations_consolidated,
            "salience_scored": result.salience_scored,
            "patterns_emitted": result.patterns_emitted,
            "narration_available": narration,
            "note": note,
            "diagnostics": diagnostics,
        }

    @app.post(f"{API_PREFIX}/reports/run")
    def reports_run(request: ReportRequest):
        """Generate a report now and return where it was written.

        This runs synchronously so the control can report exactly what it produced,
        unlike POST /reports which schedules generation in the background.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="report generation runs on the desktop; this node is not the desktop.")
        from audtheia.reports.generate import generate_report

        try:
            result = generate_report(
                settings, db,
                station_id=request.station_id, start=request.start, end=request.end,
                formats=request.formats, generated_at=_utc_now_iso(),
            )
        except Exception as exc:  # noqa: BLE001 - reported as a clear client error
            raise HTTPException(status_code=422, detail=f"could not generate the report: {exc}") from exc
        reports_dir = Path(settings.path("reports_dir")).resolve()

        def _rel(p):
            try:
                return str(Path(p).resolve().relative_to(reports_dir))
            except (ValueError, OSError):
                return str(p)

        return {
            "ran": True,
            "formats": result.formats,
            "bundle": Path(result.bundle_dir).name,
            "pdf": _rel(result.pdf_path) if result.pdf_path else None,
            "csv": [_rel(p) for p in result.csv_paths],
            "note": ("wrote " + ", ".join(result.formats) + " to the reports folder"
                     if result.formats else "no output format was produced"),
        }

    @app.get(f"{API_PREFIX}/media")
    def media_file(path: str = Query(...)):
        """Serve a stored detection frame or audio clip from inside the data directory.

        The stored path is resolved and confirmed to sit within the data directory
        before anything is read, so a crafted path cannot escape it.
        """
        data_dir = Path(settings.path("data_dir")).resolve()
        raw = Path(path)
        target = (raw if raw.is_absolute() else Path(settings.repo_root) / raw).resolve()
        if data_dir not in target.parents and target != data_dir:
            raise HTTPException(status_code=400, detail="path is outside the data directory")
        if not target.is_file():
            raise HTTPException(status_code=404, detail="no such media file")
        # Serve WAV clips as the widely-supported "audio/wav" rather than the
        # "audio/x-wav" mimetypes guesses, which some browsers refuse to play in
        # an <audio> element (the clip appears as 0:00 and never starts).
        media_type = "audio/wav" if target.suffix.lower() == ".wav" else None
        # A stored frame or clip is never changed after it is written, so the
        # browser may keep it. Without this, every refresh of a list asked for
        # every card's full-size frame again.
        return FileResponse(str(target), media_type=media_type,
                            headers={"Cache-Control": "private, max-age=86400"})

    # -- settings (a read view, and a guarded edit for allowlisted fields) --

    @app.get(f"{API_PREFIX}/settings")
    def get_settings():
        from audtheia.config import ALLOWED_HABITATS, ENVIRONMENT_TYPES

        return {
            "config": _redact(settings.raw),
            "secrets_configured": bool(getattr(settings, "secrets", None)),
            "secrets_status": _species_secret_status(settings),
            "node_role": settings.node_role,
            "editable_fields": {scope: sorted(fields.keys()) for scope, fields in _editable_field_specs().items()},
            "allowed_habitats": sorted(ALLOWED_HABITATS),
            "environment_types": list(ENVIRONMENT_TYPES),
            "note": "secrets are never returned; a listed field can be changed through the settings update path",
        }

    @app.post(f"{API_PREFIX}/settings/secrets")
    def update_secrets(request: SecretsRequest):
        """Set or clear the species-data credentials in the local secrets file.

        Only the species credentials can be set here, and only their presence is
        ever reported back, never their values. An empty string clears a
        credential. The file is written atomically and stays out of the committed
        configuration.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="credentials are managed on the desktop; this node is not the desktop.")
        values = request.values
        if not isinstance(values, dict) or not values:
            raise HTTPException(status_code=422, detail="no credential values were provided")

        path = _secrets_file_path(settings)
        current = _read_secrets_file(path)
        for key, value in values.items():
            if key not in SPECIES_SECRET_KEYS:
                raise HTTPException(status_code=422, detail=f"{key!r} is not an editable credential")
            if not isinstance(value, str):
                raise HTTPException(status_code=422, detail=f"{key} must be text")
            current[key] = value
            settings.secrets[key] = value

        _write_secrets_file(path, current)
        return {
            "secrets_status": _species_secret_status(settings),
            "note": "credentials saved to the local secrets file; they are never committed.",
        }

    @app.post(f"{API_PREFIX}/settings/update")
    def update_settings(request: SettingsUpdateRequest):
        """Apply one or more allowlisted configuration changes, or reject them all.

        Only fields named in the allowlist can be changed, so a system-owned value
        is never reachable here. The batch is applied to a working copy, the whole
        configuration is validated, and only then is it written atomically through
        the shared persist path. Any invalid change leaves the saved file untouched.
        """
        if settings.node_role != "desktop":
            raise HTTPException(
                status_code=403,
                detail="configuration is edited on the desktop; this node is not the desktop.",
            )

        changes = request.changes
        if not isinstance(changes, list) or not changes:
            raise HTTPException(status_code=422, detail="no changes were provided")

        specs = _editable_field_specs()
        draft = copy.deepcopy(settings.raw)
        warnings: list = []
        try:
            for change in changes:
                _apply_setting_change(draft, change, specs, warnings, settings.repo_root)
        except SettingsUpdateError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        original = settings.raw
        settings.raw = draft
        try:
            warnings = list(warnings) + list(_persist_settings(settings) or [])
        except BackendError as exc:
            settings.raw = original
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {
            "config": _redact(settings.raw),
            "warnings": warnings,
            "note": "saved; capture, model, and schedule changes take effect the next time the station starts.",
        }

    def _draft_station(station_id):
        """A deep copy of the configuration and the target station within it."""
        draft = copy.deepcopy(settings.raw)
        for station in draft.get("stations", []):
            if station.get("station_id") == station_id:
                return draft, station
        raise HTTPException(status_code=404, detail=f"no station with id {station_id}")

    @app.post(f"{API_PREFIX}/settings/stations/{{station_id}}/channels", status_code=201)
    def add_channel(station_id, request: ChannelRequest):
        """Add an environmental channel (a sensor) to a station.

        The channel is shaped and checked, appended to a working copy, and the
        whole configuration is validated before it is written, so a duplicate
        identifier or a malformed channel is refused with the file left untouched.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="stations are configured on the desktop; this node is not the desktop.")
        try:
            channel = _clean_channel_request(request)
        except SettingsUpdateError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        draft, station = _draft_station(station_id)
        station.setdefault("channels", []).append(channel)
        try:
            _commit_draft(settings, draft)
        except BackendError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"config": _redact(settings.raw), "note": "channel added; it takes effect the next time the station starts."}

    @app.delete(f"{API_PREFIX}/settings/stations/{{station_id}}/channels/{{channel_id}}")
    def remove_channel(station_id, channel_id):
        """Remove an environmental channel from a station."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="stations are configured on the desktop; this node is not the desktop.")
        draft, station = _draft_station(station_id)
        channels = station.get("channels", [])
        kept = [c for c in channels if c.get("id") != channel_id]
        if len(kept) == len(channels):
            raise HTTPException(status_code=404, detail=f"no channel with id {channel_id}")
        station["channels"] = kept
        try:
            _commit_draft(settings, draft)
        except BackendError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"config": _redact(settings.raw), "note": "channel removed."}

    @app.post(f"{API_PREFIX}/settings/stations/{{station_id}}/target-species", status_code=201)
    def add_target_species(station_id, request: TargetSpeciesRequest):
        """Add a target species to a station.

        A target species is a name the station is looking for; the reference fetch
        covers it, and the field model is trained on it. The name is appended to a
        working copy and the whole configuration is validated before it is written,
        so a malformed configuration is refused with the file left untouched. A
        name already present is accepted without duplicating it.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="stations are configured on the desktop; this node is not the desktop.")
        name = (request.name or "").strip()
        if not name:
            raise HTTPException(status_code=422, detail="a species name is required")
        draft, station = _draft_station(station_id)
        existing = station.setdefault("target_species", [])
        if any(isinstance(n, str) and n.strip().lower() == name.lower() for n in existing):
            return {"config": _redact(settings.raw), "note": f"{name} is already a target species."}
        existing.append(name)
        try:
            _commit_draft(settings, draft)
        except BackendError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"config": _redact(settings.raw), "note": f"added {name}; the reference fetch will cover it."}

    @app.delete(f"{API_PREFIX}/settings/stations/{{station_id}}/target-species/{{name}}")
    def remove_target_species(station_id, name: str):
        """Remove a target species from a station."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="stations are configured on the desktop; this node is not the desktop.")
        draft, station = _draft_station(station_id)
        targets = station.get("target_species", []) or []
        wanted = name.strip().lower()
        kept = [n for n in targets if not (isinstance(n, str) and n.strip().lower() == wanted)]
        if len(kept) == len(targets):
            raise HTTPException(status_code=404, detail=f"no target species named {name}")
        station["target_species"] = kept
        try:
            _commit_draft(settings, draft)
        except BackendError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"config": _redact(settings.raw), "note": f"removed {name}."}

    @app.get(f"{API_PREFIX}/sensors")
    def sensors_overview(station_id: str | None = Query(default=None)):
        """A per-station view of environmental channels and each one's latest reading.

        The configured channels come from settings; the latest value, unit,
        quality status, and marine quality flag come from the stored record. A
        channel with no readings yet is returned with a null reading, which the
        interface shows as configured but not yet reporting.
        """
        stations_out = []
        for station in settings.stations():
            sid = station.get("station_id")
            if station_id and sid != station_id:
                continue
            latest = _latest_channel_readings(db, sid)
            channels = []
            for channel in station.get("channels", []):
                channels.append({
                    "id": channel.get("id"),
                    "unit": channel.get("unit"),
                    "marine": channel.get("marine"),
                    "enabled": channel.get("enabled"),
                    "driver": channel.get("driver"),
                    "latest_reading": latest.get(channel.get("id")),
                })
            stations_out.append({
                "station_id": sid,
                "station_name": station.get("station_name"),
                "environment_type": station.get("environment_type"),
                "sensors": station.get("sensors", {}),
                "channels": channels,
            })
        return {
            "stations": stations_out,
            "note": "environmental readings are captured at each detection; a channel appears here once its station is capturing.",
        }

    @app.get(f"{API_PREFIX}/storage")
    def storage_status():
        """Live storage figures for the store this node keeps.

        Disk capacity comes from the filesystem that holds the data; the database
        and folder sizes are measured on disk; the sync backlog is the count of
        records not yet confirmed elsewhere. Reading these never changes anything.
        """
        import shutil

        db_path = Path(settings.db_path())
        data_dir = Path(settings.path("data_dir"))
        reports_dir = Path(settings.path("reports_dir"))

        anchor = next((p for p in (data_dir, db_path.parent, Path(settings.repo_root)) if p.exists()), Path("."))
        disk = {"total": None, "used": None, "free": None}
        try:
            usage = shutil.disk_usage(str(anchor))
            disk = {"total": usage.total, "used": usage.used, "free": usage.free}
        except Exception:  # noqa: BLE001 - a platform without the call reports unknown
            pass

        try:
            db_size = db_path.stat().st_size if db_path.exists() else None
        except OSError:
            db_size = None

        try:
            unsynced = db.count_unsynced()
        except Exception:  # noqa: BLE001 - a store without the syncable tables reports none
            unsynced = {}

        data_size, data_measuring = _dir_size_in_background(data_dir)
        reports_size, reports_measuring = _dir_size_in_background(reports_dir)
        return {
            "role": settings.node_role,
            "disk": disk,
            "database": {"path": str(db_path), "size": db_size},
            "data": {"path": str(data_dir), "size": data_size},
            "reports": {"path": str(reports_dir), "size": reports_size},
            "measuring": bool(data_measuring or reports_measuring),
            "unsynced": unsynced,
            "total_unsynced": sum(unsynced.values()) if unsynced else 0,
            "note": "syncing and cleaning a field station's buffer run when a Pi is connected.",
        }

    @app.post(f"{API_PREFIX}/settings/data-directory")
    def set_data_directory(request: DataDirectoryRequest):
        """Choose where captured data is stored, for example an external drive.

        Sets the data folder and the detections and GPS folders under it. It
        applies to new captures; data already written is not moved, so a person
        who wants the old data alongside the new copies it over once by hand. An
        absolute path is honored as given, which is how a store lives on another
        drive.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="storage is configured on the desktop; this node is not the desktop.")
        raw = (request.path or "").strip()
        if not raw:
            raise HTTPException(status_code=422, detail="a folder path is required")
        base = str(Path(raw).expanduser()).replace("\\", "/").rstrip("/")
        if not base:
            raise HTTPException(status_code=422, detail="a folder path is required")
        draft = copy.deepcopy(settings.raw)
        paths = draft.setdefault("paths", {})
        paths["data_dir"] = base
        paths["detections_visual_dir"] = base + "/detections/visual"
        paths["detections_audio_dir"] = base + "/detections/audio"
        paths["gps_dir"] = base + "/gps"
        try:
            _commit_draft(settings, draft)
        except BackendError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"config": _redact(settings.raw),
                "note": "new captures will be stored here; data already on disk is not moved."}

    @app.post(f"{API_PREFIX}/storage/archive")
    def archive_storage(request: ArchiveRequest):
        """Copy captured frames to a chosen folder, optionally freeing the originals.

        Exports each event in the window to the destination with a metadata
        sidecar, and, when reclaim is set, removes those frames from the active
        store only after the copy is confirmed. The observation record is never
        changed, so the science stays; only the images move. The destination must
        be outside the captured-data folder.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="archiving runs on the desktop; this node is not the desktop.")
        from audtheia.storage.archive import archive_events, ArchiveError
        try:
            result = archive_events(
                db, settings,
                target_dir=request.target_dir or "",
                start=request.start, end=request.end,
                station_id=request.station_id,
                reclaim=bool(request.reclaim),
            )
        except ArchiveError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - reported as a clear client error
            raise HTTPException(status_code=500, detail=f"could not archive: {exc}") from exc
        freed_mb = round((result.get("bytes_freed") or 0) / (1024 * 1024), 1)
        note = (f"archived {result['archived']} event(s) to {result['target']}"
                + (f"; reclaimed {result['reclaimed']} event(s), freeing about {freed_mb} MB"
                   if request.reclaim else "; originals were kept"))
        return {"ran": True, **result, "note": note}

    # -- stations: add and remove (desktop-authored configuration) ---------

    @app.post(f"{API_PREFIX}/settings/stations", status_code=201)
    def add_station(request: StationCreateRequest):
        """Create a new station with a generated identifier and safe defaults."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="stations are configured on the desktop; this node is not the desktop.")
        from audtheia.config import ENVIRONMENT_TYPES, ALLOWED_HABITATS
        from audtheia.storage.database import new_id

        name = (request.station_name or "").strip()
        if not name:
            raise HTTPException(status_code=422, detail="a station name is required")
        environment = request.environment_type
        if environment not in ENVIRONMENT_TYPES:
            raise HTTPException(status_code=422, detail=f"environment_type must be one of: {', '.join(ENVIRONMENT_TYPES)}")
        habitat = (request.habitat or "").strip() or None
        if habitat and habitat not in ALLOWED_HABITATS:
            raise HTTPException(status_code=422, detail="habitat is not in the allowed list; leave it blank or choose a listed value")

        station = _new_station_dict(new_id(), name, environment, habitat)
        draft = copy.deepcopy(settings.raw)
        draft.setdefault("stations", []).append(station)
        try:
            _commit_draft(settings, draft)
        except BackendError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"config": _redact(settings.raw), "station_id": station["station_id"], "note": "station added; add its sensors and connect its Pi from here."}

    @app.delete(f"{API_PREFIX}/settings/stations/{{station_id}}")
    def remove_station(station_id):
        """Remove a station, keeping at least one defined."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="stations are configured on the desktop; this node is not the desktop.")
        draft = copy.deepcopy(settings.raw)
        stations = draft.get("stations", [])
        kept = [s for s in stations if s.get("station_id") != station_id]
        if len(kept) == len(stations):
            raise HTTPException(status_code=404, detail=f"no station with id {station_id}")
        if not kept:
            raise HTTPException(status_code=409, detail="at least one station must remain")
        draft["stations"] = kept
        try:
            _commit_draft(settings, draft)
        except BackendError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"config": _redact(settings.raw), "note": "station removed."}

    # -- guided Pi provisioning (key-first, no password) -------------------

    def _require_station(station_id):
        for station in settings.stations():
            if station.get("station_id") == station_id:
                return station
        raise HTTPException(status_code=404, detail=f"no station with id {station_id}")

    def _pi_script() -> Path:
        return Path(settings.repo_root) / "scripts" / "bootstrap_setup_pi.py"

    @app.get(f"{API_PREFIX}/stations/{{station_id}}/provision/key")
    def provision_key(station_id):
        """The desktop's public key for a station, to authorize on the Pi at flash time."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="provisioning runs from the desktop; this node is not the desktop.")
        _require_station(station_id)
        try:
            proc = subprocess.run(
                [sys.executable, str(_pi_script()), "--station-id", station_id, "--show-key"],
                capture_output=True, text=True, cwd=str(settings.repo_root), timeout=30,
            )
        except Exception as exc:  # noqa: BLE001 - reported as a clear server error
            raise HTTPException(status_code=500, detail=f"could not produce the key: {exc}") from exc
        if proc.returncode != 0 or not proc.stdout.strip():
            raise HTTPException(status_code=500, detail=(proc.stderr or "could not produce the key").strip()[:300])
        return {
            "public_key": proc.stdout.strip(),
            "note": "authorize this key on the Pi: paste it into Raspberry Pi Imager's public-key field when flashing, or append it to ~/.ssh/authorized_keys on the Pi.",
        }

    @app.post(f"{API_PREFIX}/stations/{{station_id}}/provision")
    def start_provision(station_id, request: ProvisionRequest):
        """Begin connecting a station's Pi in the background, using key authentication."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="provisioning runs from the desktop; this node is not the desktop.")
        _require_station(station_id)
        host = (request.host or "").strip()
        user = (request.user or "").strip()
        port = int(request.port or 22)
        if not host:
            raise HTTPException(status_code=422, detail="the Pi's address is required (an IP, or a name ending in .local)")
        if not user:
            raise HTTPException(status_code=422, detail="the Pi's login user is required")

        existing = _PROVISION_JOBS.get(station_id)
        if existing and existing["proc"].poll() is None:
            raise HTTPException(status_code=409, detail="a connection is already in progress for this station")

        # Remember the connection target on the station so it need not be entered
        # again. This is additive and never required for the configuration to load.
        draft = copy.deepcopy(settings.raw)
        for station in draft.get("stations", []):
            if station.get("station_id") == station_id:
                station["provisioning"] = {"host": host, "user": user, "port": port}
        try:
            _commit_draft(settings, draft)
        except BackendError:
            pass

        log_path = Path(tempfile.gettempdir()) / f"audtheia-provision-{station_id}.log"
        log = open(log_path, "w", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                [sys.executable, str(_pi_script()), "--station-id", station_id,
                 "--host", host, "--user", user, "--port", str(port), "--key-auth"],
                stdout=log, stderr=subprocess.STDOUT, cwd=str(settings.repo_root),
            )
        finally:
            log.close()
        _PROVISION_JOBS[station_id] = {"proc": proc, "log": str(log_path), "started": _utc_now_iso()}
        return {"state": "running", "note": "connecting to the Pi; poll the status endpoint for progress."}

    @app.post(f"{API_PREFIX}/stations/{{station_id}}/push-config")
    def push_config(station_id, with_models: bool = Query(default=False)):
        """Push the station's current configuration to its already-connected Pi.

        A config edit on the desktop, such as adding a target species, reaches a
        Pi field station when it is pushed down. This sends only the updated
        configuration over the station's already-authorized key, without
        re-sending code or models, and the station applies it on its next start.
        It needs the Pi to have been connected once already (so the key is in
        place and the address is known); a station that has never been connected
        is asked to run the full connect flow in Settings first.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="configuration is pushed from the desktop; this node is not the desktop.")
        _require_station(station_id)
        station = next((s for s in settings.stations() if s.get("station_id") == station_id), None)
        prov = (station or {}).get("provisioning") or {}
        host = (prov.get("host") or "").strip()
        user = (prov.get("user") or "").strip()
        port = int(prov.get("port") or 22)
        if not host or not user:
            raise HTTPException(
                status_code=409,
                detail="this station's Pi has not been connected yet; use Connect Pi in Settings first, then changes can be pushed.",
            )
        existing = _PROVISION_JOBS.get(station_id)
        if existing and existing["proc"].poll() is None:
            raise HTTPException(status_code=409, detail="a connection or push is already in progress for this station")

        log_path = Path(tempfile.gettempdir()) / f"audtheia-provision-{station_id}.log"
        log = open(log_path, "w", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                [sys.executable, str(_pi_script()), "--station-id", station_id,
                 "--host", host, "--user", user, "--port", str(port), "--key-auth", "--settings-only",
                 *(["--with-models"] if with_models else [])],
                stdout=log, stderr=subprocess.STDOUT, cwd=str(settings.repo_root),
            )
        finally:
            log.close()
        _PROVISION_JOBS[station_id] = {"proc": proc, "log": str(log_path), "started": _utc_now_iso()}
        return {"state": "running", "note": "pushing the updated configuration to the Pi; poll the status endpoint for progress."}

    @app.get(f"{API_PREFIX}/stations/{{station_id}}/provision/status")
    def provision_status(station_id):
        """Report progress of an in-flight or finished provisioning run."""
        job = _PROVISION_JOBS.get(station_id)
        if not job:
            return {"state": "idle", "log": ""}
        returncode = job["proc"].poll()
        try:
            log_text = Path(job["log"]).read_text(encoding="utf-8")
        except OSError:
            log_text = ""
        if returncode is None:
            state = "running"
        elif returncode == 0:
            state = "succeeded"
        else:
            state = "failed"
        return {"state": state, "returncode": returncode, "started": job.get("started"), "log": log_text}

    @app.post(f"{API_PREFIX}/stations/{{station_id}}/sync")
    def sync_station_now(station_id):
        """Pull this station's records and media to the desktop now, in the background.

        The desktop drives the append-only station-to-desktop sync over ssh: the
        station exports its unconfirmed rows, the desktop imports them and fetches
        the frames and clips they reference, and the station marks them confirmed.
        The pull runs in a worker thread; the interface polls the status below.
        """
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="syncing runs from the desktop; this node is not the desktop.")
        station = _require_station(station_id)
        if not (station.get("provisioning") or {}).get("host"):
            raise HTTPException(status_code=409, detail="this station's Pi has not been connected yet; use Connect Pi in Settings first.")

        def _target(update):
            update(message="pulling the station's records and media")
            from audtheia import sync as sync_mod  # noqa: PLC0415 - deferred so import is cheap
            return sync_mod.sync_station(settings, db, station)

        if not _start_background_job("station_sync_" + station_id, _target):
            raise HTTPException(status_code=409, detail="a sync is already running for this station")
        return {"state": "running", "note": "pulling the station's records and media; poll the sync status."}

    @app.get(f"{API_PREFIX}/stations/{{station_id}}/sync")
    def sync_station_status(station_id):
        """The status of the most recent sync for a station, and the desktop backlog."""
        status = _job_snapshot("station_sync_" + station_id)
        try:
            status["unsynced_on_desktop"] = db.count_unsynced()
        except Exception:  # noqa: BLE001 - a store without the syncable tables reports none
            status["unsynced_on_desktop"] = {}
        return status

    # -- desktop capture control (start and stop the live loop) -----------

    @app.post(f"{API_PREFIX}/capture/{{station_id}}/start")
    def start_capture(station_id):
        """Start desktop capture and processing for a station in background threads."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="capture runs on the desktop; this node is not the desktop.")
        station = _require_station(station_id)
        source = ((station.get("capture", {}) or {}).get("source", {}) or {}).get("video")
        if not source:
            raise HTTPException(status_code=422, detail="set a desktop capture source for this station first (Detections, Set capture source)")

        # Desktop capture detects with the station's own screening model; without
        # it there is nothing to detect, so it is required and checked up front
        # with a clear message rather than failing cryptically deeper in.
        model = ((station.get("models", {}) or {}).get("visual_desktop", {}) or {}).get("path")
        model_path = None
        if model:
            model_path = Path(model)
            if not model_path.is_absolute():
                model_path = Path(settings.repo_root) / model_path
        if not (model_path and model_path.exists()):
            raise HTTPException(
                status_code=422,
                detail="this station has no desktop detector model in place. Edit the station and set its Desktop screening model (an ONNX file under models/); capture needs it to detect.",
            )

        with _capture_lock:
            job = _CAPTURE_JOBS.get(station_id)
            if station_id in _CAPTURE_STARTING:
                raise HTTPException(status_code=409, detail="capture is already starting for this station")
            if job and job.running():
                raise HTTPException(status_code=409, detail="capture is already running for this station")
            _CAPTURE_STARTING.add(station_id)
        try:
            from audtheia.app.orchestrator import DesktopStation

            # Capture loads only what detects. The second model and the language
            # model verify the new events once the capture ends, so they neither
            # delay the start nor compete with detection for the processor.
            desktop = DesktopStation.build_capture(settings, station_id=station_id)
            live = desktop.start_background(verify=False, on_finish=lambda: _verify_after_capture(station_id))
            _CAPTURE_JOBS[station_id] = live
        except Exception as exc:  # noqa: BLE001 - reported as a clear client error
            raise HTTPException(status_code=422, detail=f"could not start capture: {exc}") from exc
        finally:
            with _capture_lock:
                _CAPTURE_STARTING.discard(station_id)
        return {"state": "running", "note": "capturing from the source; detections appear as the model finds them, "
                                            "and are verified by the second model once the capture ends."}

    def _verify_after_capture(station_id: str) -> None:
        """Verify, in the background, the events a capture produced, once it has ended."""
        def _target(update):
            from audtheia.app.orchestrator import DesktopStation

            total = 0
            while True:
                with _capture_lock:
                    _VERIFY_AGAIN.discard(station_id)
                update(message="verifying the events from the last capture")
                total += DesktopStation.build(settings, station_id=station_id).verify_after_capture()
                with _capture_lock:
                    if station_id not in _VERIFY_AGAIN:
                        return {"verified": total}

        if not _start_background_job("verify_after_capture_" + station_id, _target):
            with _capture_lock:
                _VERIFY_AGAIN.add(station_id)

    @app.post(f"{API_PREFIX}/capture/{{station_id}}/stop")
    def stop_capture(station_id):
        """Stop a station's running desktop capture."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="capture runs on the desktop; this node is not the desktop.")
        job = _CAPTURE_JOBS.get(station_id)
        if not job:
            return {"state": "idle"}
        try:
            job.stop()
        finally:
            _CAPTURE_JOBS.pop(station_id, None)
        return {"state": "stopped"}

    @app.post(f"{API_PREFIX}/capture/{{station_id}}/audio/start")
    def start_audio_capture(station_id):
        """Start desktop acoustic capture for a station in a background thread."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="capture runs on the desktop; this node is not the desktop.")
        station = _require_station(station_id)
        source = ((station.get("capture", {}) or {}).get("source", {}) or {}).get("audio")
        if not source:
            raise HTTPException(status_code=422, detail="set a desktop audio source for this station first (Audio, Set audio source)")
        with _capture_lock:
            if station_id in _AUDIO_STARTING:
                raise HTTPException(status_code=409, detail="audio capture is already starting for this station")
            job = _AUDIO_CAPTURE_JOBS.get(station_id)
            if job and job.running():
                raise HTTPException(status_code=409, detail="audio capture is already running for this station")
            _AUDIO_STARTING.add(station_id)
            _AUDIO_START_ERRORS.pop(station_id, None)

        def _open() -> None:
            try:
                from audtheia.app.orchestrator import DesktopStation

                desktop = DesktopStation.build_audio(settings, station_id=station_id)
                _AUDIO_CAPTURE_JOBS[station_id] = desktop.start_audio_background()
            except Exception as exc:  # noqa: BLE001 - kept for the panel to show
                _AUDIO_START_ERRORS[station_id] = f"could not start audio capture: {exc}"
            finally:
                with _capture_lock:
                    _AUDIO_STARTING.discard(station_id)

        threading.Thread(target=_open, name="audtheia-audio-open-" + station_id, daemon=True).start()
        return {"state": "starting", "note": "opening the audio source; a web address is downloaded in full first, "
                                             "so a long recording takes a while before listening starts."}

    @app.post(f"{API_PREFIX}/capture/{{station_id}}/audio/stop")
    def stop_audio_capture(station_id):
        """Stop a station's running desktop acoustic capture."""
        if settings.node_role != "desktop":
            raise HTTPException(status_code=403, detail="capture runs on the desktop; this node is not the desktop.")
        job = _AUDIO_CAPTURE_JOBS.get(station_id)
        if not job:
            return {"state": "idle"}
        try:
            job.stop()
        finally:
            _AUDIO_CAPTURE_JOBS.pop(station_id, None)
        return {"state": "stopped"}

    @app.get(f"{API_PREFIX}/capture/status")
    def capture_status():
        """Which stations are currently capturing (vision and audio) on the desktop."""
        running = [sid for sid, job in _CAPTURE_JOBS.items() if job.running()]
        running_audio = [sid for sid, job in _AUDIO_CAPTURE_JOBS.items() if job.running()]
        with _capture_lock:
            starting = sorted(_CAPTURE_STARTING)
        verifying = [sid for sid in _CAPTURE_JOBS
                     if _job_snapshot("verify_after_capture_" + sid).get("status") == "running"]
        with _capture_lock:
            starting_audio = sorted(_AUDIO_STARTING)
            audio_errors = dict(_AUDIO_START_ERRORS)
        return {"running": running, "running_audio": running_audio, "starting": starting, "verifying": verifying,
                "starting_audio": starting_audio, "audio_start_errors": audio_errors}

    # -- static frontend (served locally, present from a later step) ------

    _mount_static(app, settings, StaticFiles)

    return app


def _mount_static(app, settings, StaticFiles) -> None:
    """Mount the single-page frontend if its files are present.

    The frontend is added in a later step. Until its directory exists this does
    nothing, so the backend runs on its own with the API fully available.
    """
    try:
        static_dir = Path(settings.path("static_dir")) if "static_dir" in settings.raw.get("paths", {}) else None
    except Exception:  # noqa: BLE001 - a missing path key simply means no frontend yet
        static_dir = None
    if static_dir is None:
        # Fall back to the conventional location next to this module.
        candidate = Path(__file__).resolve().parent / "static"
        static_dir = candidate if candidate.is_dir() and any(candidate.iterdir()) else None
    if static_dir and static_dir.is_dir() and any(static_dir.iterdir()):
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")


# ===========================================================================
# Running the server
# ===========================================================================


def run(settings=None, database=None) -> None:
    """Start the backend on the configured host and port.

    Loads configuration and opens the database if they are not supplied, then
    serves until interrupted. Binds to the loopback address by default, so the
    interface is reachable only from the desktop it runs on.
    """
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise BackendDependencyError(
            "Running the backend needs the uvicorn server, which is not "
            "installed. Install it with: pip install uvicorn"
        ) from exc

    if settings is None:
        from audtheia.config import load_settings
        settings = load_settings()
    if database is None:
        from audtheia.storage.database import Database
        database = Database(settings.db_path(), **settings.database_kwargs())

    # Self-heal the schema on every launch, so a database created by an earlier
    # version gains any table added since (for example the per-frame review
    # table) with no manual migration step. This only ever creates a missing
    # table; it never alters or drops an existing one, so data is untouched. It
    # is best-effort: a schema that cannot be read must not stop the server from
    # starting on a database that is already complete.
    try:
        schema = settings.schema_path()
        if schema and Path(schema).is_file():
            database.ensure_schema(schema)
    except Exception as exc:  # noqa: BLE001 - startup must not hinge on a self-heal
        print(f"Note: could not auto-apply the schema ({exc}); "
              "an existing database still runs, but a newly added table may be missing.", file=sys.stderr)

    app = create_app(settings, database)
    server = settings.raw.get("server", {})
    host = server.get("host", "127.0.0.1")
    port = int(server.get("port", 8000))
    uvicorn.run(app, host=host, port=port)


def main() -> None:
    run()


if __name__ == "__main__":
    main()
