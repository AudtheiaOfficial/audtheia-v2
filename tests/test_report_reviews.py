"""The report shows the expert's verdict on every call and counts the reviewed record.

Path: tests/test_report_reviews.py

A report used to count every species a detection model called, including calls
an expert had rejected, and never showed the expert's verdict on an event. A
reader could not tell a confirmed bird from one the expert ruled out. These
checks build a small record with each kind of verdict and prove that:

  - Each detection carries the verdict standing on it: a verdict on one
    detection wins; a whole-event verdict applies to a single-detection event,
    and a whole-event rejection applies to every detection; a whole-event
    confirmation on a several-species event applies to none of them.
  - The sentence shown for each verdict says what the expert decided.
  - The species the models called and the species left after review are
    counted apart: a rejected call is left out, a corrected call counts as the
    species the expert named, and a call nobody reviewed is not counted.
  - The summary paragraph states the review and names the most frequent species
    from the reviewed record, never a rejected one.
  - The CSV bundle carries the verdict beside each call and the reviewed counts.
  - The report window says its end is not included.

Everything is written under a temporary directory; nothing in the repository's
data, database or reports folders is touched.
"""

from __future__ import annotations

import csv
import sys
import tempfile
from datetime import timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import test_reports as tr  # noqa: E402  (reuse its real-storage seeding)
import test_server as ts  # noqa: E402  (reuse its temporary settings)
from audtheia.reports import generate as gen  # noqa: E402
from audtheia.storage.database import ChildDetection, Observation, new_id  # noqa: E402

_checks = 0
WINDOW = ("2026-07-01T00:00:00Z", "2026-08-01T00:00:00Z")


def check(label: str, condition: bool) -> None:
    global _checks
    if not condition:
        raise AssertionError(label)
    _checks += 1
    print(f"  ok  {label}")


def event(db, name: str, when: str, trigger: str, calls: list) -> tuple:
    """One event with its calls; calls are (scientific_name, gbif_key, common_name)."""
    oid = new_id()
    children = [ChildDetection(id=new_id(), observation_id=oid, modality=("audio" if trigger == "audio" else "vision"),
                               created_at=when, gbif_usage_key=key, scientific_name=sci, common_name=common,
                               confidence=0.9) for sci, key, common in calls]
    db.insert_observation(Observation(
        id=oid, event_name=name, station_id=tr.FOREST_ID, trigger_source=trigger, first_seen=when,
        last_seen=when, duration=5.0, data_source="model", created_at=when, qc_state="qc_passed",
        audio_clip_path=(f"data/detections/audio/{name}.wav" if trigger == "audio" else None)),
        children=children)
    return oid, [c.id for c in children]


def run() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        settings = ts.make_settings(tmp)
        db = tr.fresh_db(tmp)
        tr.seed(db)

        # A clip with three calls, each judged on its own: one confirmed, one
        # rejected, one corrected to another species.
        clip, (wren, gull, jay_call) = event(db, "F_clip", "2026-07-02T06:00:00Z", "audio", [
            ("Thryothorus ludovicianus", "2493801", "Carolina Wren"),
            ("Leucophaeus atricilla", "2481184", "Laughing Gull"),
            ("Corvus ossifragus", "2482507", "Fish Crow"),
        ])
        db.add_correction(clip, verdict="confirm", corrector="tester", detection_id=wren, modality="audio")
        db.add_correction(clip, verdict="reject", corrector="tester", detection_id=gull, modality="audio")
        db.add_correction(clip, verdict="relabel", corrector="tester", detection_id=jay_call, modality="audio",
                          corrected_scientific_name="Cyanocitta cristata", corrected_common_name="Blue Jay",
                          corrected_gbif_usage_key="2482593")
        # A single-call visual event rejected as a whole: nothing was there.
        empty, (empty_call,) = event(db, "F_empty", "2026-07-03T06:00:00Z", "vision", [
            ("Thryothorus ludovicianus", "2493801", "Carolina Wren")])
        db.add_correction(empty, verdict="reject", corrector="tester", modality="vision")
        # A single-call event confirmed as a whole.
        whole, (whole_call,) = event(db, "F_whole", "2026-07-04T06:00:00Z", "vision", [
            ("Thryothorus ludovicianus", "2493801", "Carolina Wren")])
        db.add_correction(whole, verdict="confirm", corrector="tester", modality="vision")
        # Two calls with only an old whole-event confirmation, which names neither.
        pair, (pair_a, pair_b) = event(db, "F_pair", "2026-07-05T06:00:00Z", "audio", [
            ("Thryothorus ludovicianus", "2493801", "Carolina Wren"),
            ("Baeolophus bicolor", "2487887", "Tufted Titmouse")])
        db.add_correction(pair, verdict="confirm", corrector="tester", modality="audio")
        # A call nobody has reviewed.
        _, (fresh_call,) = event(db, "F_fresh", "2026-07-06T06:00:00Z", "audio", [
            ("Poecile carolinensis", "2487844", "Carolina Chickadee")])

        model = gen.ReportGenerator(settings, db)._gather(
            station_id=tr.FOREST_ID, start=WINDOW[0], end=WINDOW[1],
            generated_at="2026-08-01T00:00:00Z", tz=timezone.utc)
        recs = {r.observation["event_name"]: r for r in model.records}

        print("\n[1] The verdict standing on each detection")
        verdict = lambda rec, det: (rec.reviews.get(det) or {}).get("verdict")  # noqa: E731
        check("a verdict on one detection is that detection's",
              (verdict(recs["F_clip"], wren), verdict(recs["F_clip"], gull), verdict(recs["F_clip"], jay_call))
              == ("confirm", "reject", "relabel"))
        check("a whole-event rejection applies to its detection", verdict(recs["F_empty"], empty_call) == "reject")
        check("a whole-event confirmation applies to a single-detection event",
              verdict(recs["F_whole"], whole_call) == "confirm")
        check("a whole-event confirmation on two calls applies to neither",
              verdict(recs["F_pair"], pair_a) is None and verdict(recs["F_pair"], pair_b) is None)
        check("an unreviewed call has no verdict", verdict(recs["F_fresh"], fresh_call) is None)

        print("\n[2] The sentence shown for each verdict")
        text = lambda name, det: gen._review_text(recs[name], {"id": det}, model.taxa)  # noqa: E731
        check("a confirmation reads as confirmed", text("F_clip", wren).startswith("confirmed by an expert"))
        check("a rejection of one call says that species was not present",
              text("F_clip", gull).startswith("rejected by an expert: this species was not present"))
        check("a correction names the species the expert chose",
              text("F_clip", jay_call).startswith("corrected by an expert to Cyanocitta cristata"))
        check("a whole-event rejection says no organism was present",
              text("F_empty", empty_call).startswith("rejected by an expert: no organism present"))
        check("a call covered only by a whole-event review says so",
              text("F_pair", pair_a).startswith("not yet reviewed for this species"))
        check("an unreviewed call reads as not yet reviewed", text("F_fresh", fresh_call) == "not yet reviewed")

        print("\n[3] Species as called and after review")
        a = model.analytics
        names = a["taxon_display_names"]
        called_names = {names[k] for k in a["taxon_event_counts"]}
        check("the species the models called include the rejected gull",
              any("Leucophaeus" in n for n in called_names))
        reviewed = {a["reviewed_taxon_display_names"][k]: v for k, v in a["reviewed_taxon_event_counts"].items()}
        check("after review the rejected gull is gone", not any("Leucophaeus" in n for n in reviewed))
        check("after review the corrected call counts as the species the expert named",
              any("Cyanocitta" in n for n in reviewed) and not any("Corvus" in n for n in reviewed))
        check("after review an unreviewed call is not counted", not any("Poecile" in n for n in reviewed))
        wren_n = next(v for n, v in reviewed.items() if "Thryothorus" in n)
        check("the wren counts the clip and the confirmed event, not the rejected or unjudged ones", wren_n == 2)
        check("the reviewed species count matches", a["reviewed_species_richness"] == 2)
        check("the review tallies are right", a["detection_reviews"] ==
              {"confirmed": 2, "corrected": 1, "rejected": 2, "not_reviewed": 3})

        print("\n[4] The summary paragraph")
        para = gen._summary_narrative(model)
        check("it states the review with its counts",
              "An expert reviewed 5 of 8 detections, confirming 2, correcting 1 to another species and "
              "rejecting 2; after that review, 2 taxa are confirmed, and 3 detections are not yet reviewed." in para)
        check("it names the most frequent species from the reviewed record",
              "Among the records confirmed by expert review, the most frequent were" in para
              and "Leucophaeus" not in para.split("most frequent were")[1])
        check("the window says its end is not included", "the end not included" in gen._describe_window(model))

        print("\n[5] The CSV bundle")
        out = tmp / "out"
        result = gen.generate_report(settings, db, station_id=tr.FOREST_ID, start=WINDOW[0], end=WINDOW[1],
                                     formats=["csv"], output_dir=out)
        folder = result.bundle_dir / "csv"
        with open(folder / "audio.csv", encoding="utf-8") as fh:
            rows = {r["detection_id"]: r for r in csv.DictReader(fh)}
        check("each sound call carries its verdict",
              (rows[wren]["expert_verdict"], rows[gull]["expert_verdict"], rows[jay_call]["expert_verdict"],
               rows[fresh_call]["expert_verdict"]) == ("confirmed", "rejected", "corrected", "not_reviewed"))
        check("a correction carries the species named", rows[jay_call]["expert_scientific_name"] == "Cyanocitta cristata")
        with open(folder / "detections.csv", encoding="utf-8") as fh:
            vis = {r["detection_id"]: r for r in csv.DictReader(fh)}
        check("each visual call carries its verdict",
              (vis[empty_call]["expert_verdict"], vis[whole_call]["expert_verdict"]) == ("rejected", "confirmed"))
        with open(folder / "analytics.csv", encoding="utf-8") as fh:
            metrics = [(r["metric"], r["key"], r["value"]) for r in csv.DictReader(fh)]
        check("the analytics carry the reviewed species count", ("reviewed_species_richness", "", "2") in metrics)
        check("the analytics carry the review tallies", ("detection_reviews", "rejected", "2") in metrics)

    print(f"\nAll {_checks} report review checks passed.")


if __name__ == "__main__":
    try:
        run()
    except AssertionError as exc:
        print(f"FAILED: {exc}")
        sys.exit(1)
