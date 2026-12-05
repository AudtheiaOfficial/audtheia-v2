"""Verification and storage controls load and walk only what they need.

Path: tests/test_verification_runs.py

Run verification built a full desktop station for every station, loading the
desktop verification model from disk each time, even for stations with nothing
waiting; quality control, skills and the longitudinal pass loaded it too, though
none of them verifies. The storage panel walked every saved frame before it
answered. These checks prove that:

  - Run verification builds only stations with an event waiting, and stations
    built in one run share the models they load.
  - Finalize quality control and the longitudinal pass load no verification
    model.
  - The storage figures answer at once while a folder is measured in the
    background, then report the measured size.

Model loading is replaced by counters and the database is temporary; nothing
in the repository's data, database or reports folders is touched.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from audtheia.app import orchestrator as orch  # noqa: E402
from audtheia.app.orchestrator import DesktopStation, NullInterpreter, NullVerifier  # noqa: E402
from audtheia.config import load_settings  # noqa: E402
from audtheia.storage.database import ChildDetection, Database, Observation, Station, new_id  # noqa: E402

_checks = 0


def check(label: str, condition: bool) -> None:
    global _checks
    if not condition:
        raise AssertionError(label)
    _checks += 1
    print(f"  ok  {label}")


def waiting_event(db, station_id: str) -> str:
    oid = new_id()
    db.insert_observation(Observation(
        id=oid, event_name=f"ev_{oid[:6]}", station_id=station_id, trigger_source="vision",
        first_seen="2026-07-01T00:00:00Z", last_seen="2026-07-01T00:00:01Z", duration=1.0,
        data_source="model", created_at="2026-07-01T00:00:02Z", qc_state="qc_passed"),
        children=[ChildDetection(id=new_id(), observation_id=oid, modality="vision",
                                 created_at="2026-07-01T00:00:02Z", common_name="x", confidence=0.9)])
    return oid


def run() -> None:
    from fastapi.testclient import TestClient
    from audtheia.app import server as srv

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        settings = load_settings()
        settings.raw["node"]["role"] = "desktop"
        settings.raw["paths"]["db_path"] = str(tmp / "audtheia.db")
        settings.raw["paths"]["data_dir"] = str(tmp / "data")
        settings.raw["paths"]["reports_dir"] = str(tmp / "reports")
        db = Database(settings.db_path(), **settings.database_kwargs())
        db.initialize_schema(settings.schema_path())
        stations = settings.stations()
        for st in stations:
            db.create_station(Station(id=st["station_id"], station_name=st["station_name"],
                                      environment_type=st["environment_type"], created_at="2026-01-01T00:00:00Z"))
        busy = [st["station_id"] for st in stations[:2]]
        for sid in busy:
            waiting_event(db, sid)

        loads = {"visual": 0, "sound": 0, "llm": 0}
        built = []
        original = (DesktopStation._build_verifier, DesktopStation._build_acoustic_verifier,
                    DesktopStation._build_llm_backends, DesktopStation.verify_pending)

        def visual(settings_, station):
            loads["visual"] += 1
            return NullVerifier()

        def sound(settings_):
            loads["sound"] += 1
            return None

        def llm(settings_):
            loads["llm"] += 1
            return NullInterpreter(), None

        def verify_pending(self):
            built.append(self._station_id)
            return 0

        DesktopStation._build_verifier = staticmethod(visual)
        DesktopStation._build_acoustic_verifier = staticmethod(sound)
        DesktopStation._build_llm_backends = staticmethod(llm)
        DesktopStation.verify_pending = verify_pending
        try:
            client = TestClient(srv.create_app(settings, db))

            print("\n[1] Run verification")
            r = client.post("/api/verify/run")
            check("the run succeeds", r.status_code == 200)
            check("only stations with an event waiting are built", sorted(built) == sorted(busy))
            check("the visual verifier is loaded once for the whole run", loads["visual"] == 1)
            check("the sound verifier and the language model are loaded once", loads["sound"] == 1 and loads["llm"] == 1)

            print("\n[2] Work that does not verify")
            before = dict(loads)
            r = client.post("/api/qc/run")
            check("finalize quality control succeeds", r.status_code == 200)
            check("finalize quality control loads no model", loads == before)
            st = DesktopStation.build(settings, station_id=busy[0], verifiers=False)
            check("a station built for the longitudinal pass loads no verification model",
                  loads["visual"] == before["visual"] and loads["sound"] == before["sound"]
                  and st.verifier_configured is False)
        finally:
            (DesktopStation._build_verifier, DesktopStation._build_acoustic_verifier,
             DesktopStation._build_llm_backends, DesktopStation.verify_pending) = (
                staticmethod(original[0]), staticmethod(original[1]), staticmethod(original[2]), original[3])

        print("\n[3] Storage figures")
        data = tmp / "data"
        (data / "detections").mkdir(parents=True)
        (data / "detections" / "a.bin").write_bytes(b"x" * 1000)
        (data / "b.bin").write_bytes(b"y" * 24)
        srv._DIR_SIZE_CACHE.clear()
        first = client.get("/api/storage").json()
        check("the first answer comes at once, marked as measuring",
              first["measuring"] is True and first["data"]["size"] in (None, 1024))
        for _ in range(50):
            later = client.get("/api/storage").json()
            if not later["measuring"]:
                break
            time.sleep(0.1)
        check("once measured, the data folder size is exact and no longer measuring",
              later["measuring"] is False and later["data"]["size"] == 1024)
        check("a folder that does not exist yet reads as empty, not as still measuring",
              later["reports"]["size"] == 0)

    print(f"\nAll {_checks} verification and storage checks passed.")


if __name__ == "__main__":
    try:
        run()
    except AssertionError as exc:
        print(f"FAILED: {exc}")
        sys.exit(1)
