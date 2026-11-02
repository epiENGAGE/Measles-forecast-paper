# -*- coding: utf-8 -*-
"""Incremental JHU -> saved forecast CSVs -> SQLite -> portable HTML at 09:00.

SAVE IN: C:/Users/nj7786/Downloads/MeaslesUS/code/JHU_DAILY_DASHBOARD_AUTOMATION.py
OPEN IN SPYDER and press F5 ONCE to install the Windows scheduled task.
The task uses sys.executable (the same Python executable working inside Spyder).

Running in Spyder / F5: install the schedule; it does NOT refit models.
Running from Windows Task Scheduler: python this_script.py --run
To run an update check immediately: change RUN_NOW_WHEN_F5 to True, then press F5.
To remove the schedule: python this_script.py --uninstall (or Task Scheduler).

Requires the EXISTING MeaslesUS project, including the code scripts, final
predictor files, and CREATE_NEW_MEASLES_DASHBOARD_LATEST_DEFAULT.py in code/.
Python's standard library handles the automation; forecasting needs the same
scientific packages as the user's existing analysis scripts.

Safety: never replaces the existing SQLite or HTML until every stage succeeds;
retains old forecasts and historical JHU snapshots; writes a detailed log.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# ============================== USER SETTINGS ==============================
PROJECT_ROOT = Path(r"C:\Users\nj7786\Downloads\MeaslesUS")
RUN_NOW_WHEN_F5 = False  # True = check immediately as well as installing 9AM task
DAILY_TIME = "12:13"      # 9 AM in the WINDOWS COMPUTER'S LOCAL TIME ZONE
DRAWS = 300
WORKERS = 1               # safe on Windows; raise after validating pipeline
GITHUB_REPO = "CSSEGISandData/measles_data"
GITHUB_FILE = "measles_county_all_updates.csv"
DASHBOARD_SCRIPT = "CREATE_NEW_MEASLES_DASHBOARD_LATEST_DEFAULT.py"
# You may change the HTML output path without changing the source or forecast DB.
DASHBOARD_OUTPUT = PROJECT_ROOT / "MEASLES_LATEST.html"
# If map_results.sqlite is in a different folder, set its full path here.
SQLITE_PATH = PROJECT_ROOT / "code" / "data" / "map_results.sqlite"
# Optional: set the GITHUB_TOKEN environment variable to increase API limits.
TASK_NAME = "Measles JHU Daily Dashboard 9AM"
# ==========================================================================

ROOT = PROJECT_ROOT
CODE = ROOT / "code"
SOURCES = ROOT / "historical_county_snapshots"
MANIFEST = SOURCES / "snapshot_manifest.csv"
STATE_FILE = ROOT / "jhu_daily_automation_state.json"
LOGS = ROOT / "automation_logs"
SCHEDULES = ("weekly", "four_week")
PRIORS = ("uniform", "population", "surveillance")
RULES = ("A_never", "B_local4", "C_local8", "D_neighborhood4_hops2")


def log(msg):
    print(dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def safe_atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".downloading")
    try:
        with temp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_state():
    if not STATE_FILE.exists():
        return {}
    return json.loads(STATE_FILE.read_text(encoding="utf-8"))


def save_state(obj):
    safe_atomic_write(STATE_FILE, json.dumps(obj, indent=2).encode("utf-8"))


def _github_json(path, params):
    url = "https://api.github.com" + path + "?" + urllib.parse.urlencode(params)
    headers = {"Accept": "application/vnd.github+json",
               "User-Agent": "MeaslesUS-surveillance-auto-updater/1.0",
               "X-GitHub-Api-Version": "2022-11-28"}
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=35) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as e:
        if e.code in (403, 429):
            raise RuntimeError("GitHub API rate limit or access restriction. "
                               "Set GITHUB_TOKEN or try later; dashboard was NOT changed.") from e
        raise


def commits_since_local(known):
    """Walk the file-specific commit history, newest first, until a known SHA.

    This fetches every intervening snapshot, not just the latest GitHub HEAD.
    """
    unseen = []
    for page in range(1, 21):
        rows = _github_json("/repos/" + GITHUB_REPO + "/commits",
                            {"path": GITHUB_FILE, "per_page": 100, "page": page})
        if not isinstance(rows, list):
            raise RuntimeError("Unexpected GitHub response; not modifying anything")
        if not rows:
            return unseen
        for item in rows:
            sha = item.get("sha", "")
            if sha in known:
                return unseen
            stamp = item.get("commit", {}).get("committer", {}).get("date")
            if not (len(sha) == 40 and all(c in "0123456789abcdef" for c in sha)
                    and stamp and stamp.endswith("Z")):
                raise ValueError("Unexpected GitHub SHA/commit timestamp")
            unseen.append({"commit_hash": sha, "snapshot_timestamp": stamp})
    raise RuntimeError("More than 2000 unseen commits. Refusing partial ingestion.")


def existing_manifest():
    if not MANIFEST.exists():
        raise FileNotFoundError("Missing " + str(MANIFEST) +
                                "; use your EXISTING historical snapshot project")
    with MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        names = list(reader.fieldnames or [])
        old = list(reader)
    required = {"commit_hash", "snapshot_timestamp", "source_file"}
    if not required.issubset(names):
        raise ValueError("Manifest missing required columns: " + str(required - set(names)))
    existing = {r["commit_hash"] for r in old if r.get("source_file") == GITHUB_FILE}
    return names, old, existing


def valid_csv_snapshot(data: bytes):
    """Basic format safety check; does not modify or interpret JHU case data."""
    text = data[:8000].decode("utf-8-sig")
    head = next(csv.reader(text.splitlines()))
    needed = {"location_id", "date", "value"}
    if not needed.issubset(head):
        raise ValueError(f"JHU snapshot columns changed: {head}")
    if len(data) < 50:
        raise ValueError("JHU file looks truncated")


def download_commit_csv(info):
    sha = info["commit_hash"]
    stamp = info["snapshot_timestamp"]
    day = stamp[:10]  # GitHub's UTC committer date: consistent with replay_jhu_commits.py
    path = SOURCES / "measles_county_all_updates" / (day + "_" + sha[:12] + ".csv")
    if path.exists():
        valid_csv_snapshot(path.read_bytes())
        return path
    # Pin to the immutable full SHA, never download the moving main branch.
    url = ("https://raw.githubusercontent.com/" + GITHUB_REPO + "/" + sha + "/" + GITHUB_FILE)
    request = urllib.request.Request(url, headers={"User-Agent": "MeaslesUS-archive/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read(80_000_001)
    if len(data) > 80_000_000:
        raise ValueError("JHU snapshot unexpectedly large; check manually")
    valid_csv_snapshot(data)
    safe_atomic_write(path, data)
    log(f"Archived {sha[:12]} at {path} ({len(data):,} bytes)")
    return path


def update_manifest(names, rows, added_with_files):
    if not added_with_files:
        return
    for info, path in added_with_files:
        r = {key: "" for key in names}
        r.update({"commit_hash": info["commit_hash"],
                  "snapshot_timestamp": info["snapshot_timestamp"],
                  "source_file": GITHUB_FILE})
        if "snapshot_path" in names:
            r["snapshot_path"] = str(path)
        # Preserve user-specific manifest columns; unknown additional columns left blank.
        rows.append(r)
    # Keep prior manifest data untouched other than adding the new unique rows.
    with tempfile.NamedTemporaryFile("w", suffix=".csv", newline="", encoding="utf-8",
                                     dir=str(MANIFEST.parent), delete=False) as f:
        temp = Path(f.name)
        writer = csv.DictWriter(f, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    try:
        os.replace(temp, MANIFEST)
    finally:
        temp.unlink(missing_ok=True)


def verify_project():
    required = ["replay_jhu_commits.py",
                "run_latent_sa_rolling_ALL_TIMESTAMPS_PARALLEL.py",
                "run_latent_sa_2D_REENTRY.py", DASHBOARD_SCRIPT]
    missing = [str(CODE / name) for name in required if not (CODE / name).is_file()]
    static = ROOT / "final"
    trained = static / "ks_latest"
    if not trained.exists():
        trained = ROOT / "ks_latest"
    for p in [static / "national.pkl", trained / "c.pkl", trained / "D.npy"]:
        if not p.is_file():
            missing.append(str(p))
    county_geo = locate_counties()
    if county_geo is None:
        missing.append("counties.geojson (expected MeaslesUS/data or MeaslesUS)")
    if not (SQLITE_PATH and Path(SQLITE_PATH).is_file()) and not (ROOT / "map_results.sqlite").is_file() and not (ROOT / "data" / "map_results.sqlite").is_file():
        missing.append("map_results.sqlite (existing forecast database)")
    if missing:
        raise FileNotFoundError("Required existing project files missing:\n" + "\n".join(missing))

def locate_counties():
    return ROOT / "measles-risk-web" / "site" / "data" / "counties.geojson"


def locate_sqlite():
    if SQLITE_PATH is not None:
        return Path(SQLITE_PATH)
    a, b = ROOT / "map_results.sqlite", ROOT / "data" / "map_results.sqlite"
    if a.is_file() and b.is_file():
        raise ValueError("Found TWO databases. Set SQLITE_PATH explicitly to avoid updating the wrong one")
    if a.is_file():
        return a
    if b.is_file():
        return b
    return ROOT / "data" / "map_results.sqlite"


def run_analysis_script(filename, *args):
    path = CODE / filename
    cmd = [sys.executable, "-u", str(path), "--root", str(ROOT), *args]
    log("RUN " + " ".join(cmd[1:]))
    # The scheduled task uses the same Python environment as Spyder.
    env = os.environ.copy()
    env.update({"PYTHONUNBUFFERED": "1", "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def _pending_source_rows(shas):
    """Construct one source record per pending REAL JHU SHA, with no historic fits.

    Matches replay_jhu_commits.py's Friday-week cutoff and archived CSV names.
    This entirely avoids the baseline JHU replay and pseudo-precommit analysis.
    """
    with MANIFEST.open(newline="",encoding="utf-8-sig") as file:
        rows=list(csv.DictReader(file))
    indexed={r["commit_hash"]:r for r in rows
             if r.get("source_file")==GITHUB_FILE}
    result=[]
    for sha in shas:
        if len(sha)!=40 or not all(x in "0123456789abcdef" for x in sha):
            raise ValueError("Expected a full JHU commit SHA: " + repr(sha))
        if sha not in indexed:
            raise ValueError("Pending SHA missing from snapshot manifest: "+sha)
        record=indexed[sha]
        stamp=record["snapshot_timestamp"]
        issued=dt.date.fromisoformat(stamp[:10])
        last=issued-dt.timedelta(days=(issued.weekday()-4)%7)
        if last<dt.date(2025,1,3):
            raise ValueError("No completed model weeks by " + stamp)
        csvfile=SOURCES / GITHUB_FILE.replace(".csv","") / (stamp[:10]+"_"+sha[:12]+".csv")
        if not csvfile.is_file():
            raise FileNotFoundError("Archived JHU snapshot not found: " + str(csvfile))
        result.append(dict(commit_hash=sha,snapshot_timestamp=stamp,
                           last_completed_week_end=last.isoformat(),
                           source_csv=str(csvfile),phase="actual_jhu_commit",
                           is_actual_git_commit=True))
    return result


def _forecast_stage(stage, shas):
    """Run the existing forecast code for exactly these SHA rows, never all timestamps.

    Invoked in a fresh Python subprocess so model arrays are released between
    the original and the 2D recurrent-episode passes. Existing numerical model,
    random seeds, 300 draws, and all dashboard scenario outputs are unchanged.
    """
    sys.path[:0]=[str(CODE),str(ROOT)]
    schedules=[("weekly",1),("four_week",4)]
    tasks=[(i,len(shas),row) for i,row in enumerate(_pending_source_rows(shas),1)]
    if stage=="original":
        import run_latent_sa_rolling_ALL_TIMESTAMPS_PARALLEL as m
        m._initialize_forecast_worker(str(ROOT), DRAWS, 20261014, False, schedules)
        run=m._run_one_forecast_snapshot
    elif stage=="reentry":
        import run_latent_sa_2D_REENTRY as m
        adjacency=m._ensure_adjacency(ROOT,None)
        m._worker_setup(str(ROOT),str(adjacency), DRAWS,20261014,False,schedules,True)
        run=m._worker_one
    else:
        raise ValueError("Unknown stage "+str(stage))
    for task in tasks:
        _,result=run(task)
        if not result:
            raise RuntimeError(f"No {stage} forecasts produced for {task[2]['commit_hash']}")
        log(f"{stage} {task[0]}/{len(tasks)}: {len(result)} saved/reused scenario forecasts")


def run_pending_forecasts(stage, shas):
    """A subprocess for each model family avoids carrying 2 sets of huge matrices."""
    LOGS.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", prefix="pending_", encoding="utf-8",
                                     dir=str(LOGS), delete=False) as f:
        file=Path(f.name)
        json.dump(shas,f)
    try:
        cmd=[sys.executable,"-u",str(Path(__file__).resolve()),
             "--forecast-stage",stage,"--shas-file",str(file)]
        log(f"Forecasting {len(shas)} pending snapshot(s) in {stage} stage only")
        env=os.environ.copy()
        env.update({"PYTHONUNBUFFERED":"1","OPENBLAS_NUM_THREADS":"1",
                    "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
        with subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
            for line in proc.stdout:
                print(line,end="",flush=True)
            code=proc.wait()
        if code!=0:
            raise RuntimeError(f"{stage} forecast subprocess exited with code {code}; dashboard unchanged")
    finally:
        file.unlink(missing_ok=True)


def output_folder(sha):
    # Follow the implementation of _outname() in the user's existing script.
    if sha.startswith("simulated_precommit_"):
        return sha
    return sha[:12]


def verify_new_forecasts(shas):
    for sha in shas:
        dirname = output_folder(sha)
        # source script _outname uses commit-specific folder names; check below.
        for schedule in SCHEDULES:
            for allocation in PRIORS:
                original = ROOT / "latent_county_sa_rolling" / dirname / schedule / allocation
                if not (original / "county_forecasts.csv").is_file() or not (original / "metadata.json").is_file():
                    raise FileNotFoundError("Original model output absent: " + str(original))
                for rule in RULES:
                    target = (ROOT / "latent_county_sa_rolling_2d" / dirname /
                              schedule / rule / allocation)
                    if not (target / "county_forecasts.csv").is_file() or not (target / "metadata.json").is_file():
                        raise FileNotFoundError("2D model output absent: " + str(target))


def normalized_fips(value):
    value = str(value).strip()
    if not value.isdigit() or len(value) > 5:
        raise ValueError("Invalid county FIPS: " + repr(value))
    return value.zfill(5)


def read_forecast_payload(path):
    by_fips = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        required = {"fips", "forecast_probability", "probability_still_at_risk", "panel_status"}
        if not required.issubset(cols):
            raise ValueError(f"{path}: missing {required-cols}")
        for r in reader:
            fips = normalized_fips(r["fips"])
            if fips in by_fips:
                raise ValueError(f"{path}: duplicate {fips}")
            p, eligible = r["forecast_probability"], r["probability_still_at_risk"]
            for v in (p, eligible):
                if v and v.strip().lower() not in ("nan", "none"):
                    fv = float(v)
                    if not 0 <= fv <= 1:
                        raise ValueError(f"Out-of-range probability/eligibility for {fips}")
            p = "" if p.strip().lower() in ("nan", "none") else p
            eligible = "" if eligible.strip().lower() in ("nan", "none") else eligible
            panel = "1" if r["panel_status"] == "included_training_panel" else "0"
            by_fips[fips] = (p, eligible, panel)
    if not 2500 <= len(by_fips) <= 4000:
        raise ValueError(f"Unexpected county total {len(by_fips)} in {path}")
    lines = ["fips,p,eligibility,in_panel"]
    for fips in sorted(by_fips):
        lines.append(",".join((fips, *by_fips[fips])))
    return len(by_fips), gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), compresslevel=6)


def init_db(conn):
    conn.execute('''CREATE TABLE IF NOT EXISTS runs (
      run_id INTEGER PRIMARY KEY,
      dataset TEXT NOT NULL,
      forecast_week_end TEXT NOT NULL,
      last_completed_week_end TEXT NOT NULL,
      snapshot_timestamp TEXT NOT NULL,
      commit_hash TEXT NOT NULL,
      refit_schedule TEXT NOT NULL,
      reentry_rule TEXT NOT NULL,
      allocation TEXT NOT NULL,
      county_count INTEGER NOT NULL,
      payload BLOB NOT NULL,
      UNIQUE(dataset, commit_hash, refit_schedule, reentry_rule, allocation)
    )''')
    conn.execute('''CREATE INDEX IF NOT EXISTS runs_lookup ON
      runs(dataset,refit_schedule,reentry_rule,allocation,snapshot_timestamp)''')


def index_metadata(root, sha, dataset, schedule, rule, allocation):
    dirname = output_folder(sha)
    if dataset == "rolling_sa":
        src = root / "latent_county_sa_rolling" / dirname / schedule / allocation
    else:
        src = root / "latent_county_sa_rolling_2d" / dirname / schedule / rule / allocation
    meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    if str(meta.get("commit_hash")) != str(sha):
        raise ValueError(f"Metadata does not match {sha}: {src}")
    last = str(meta["last_completed_week_end"])[:10]
    week = (dt.date.fromisoformat(last) + dt.timedelta(days=7)).isoformat()
    return src / "county_forecasts.csv", last, week, str(meta["snapshot_timestamp"])


def update_sqlite(shas):
    """Transactional SQLite update; never edits live DB in place."""
    dest = locate_sqlite()
    if not dest.is_file():
        raise FileNotFoundError("Existing forecast database not found: " + str(dest) +
             ". Set SQLITE_PATH at the top of this script to your ACTUAL map_results.sqlite. " +
             "Refusing to create a database containing only new snapshots.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = dest.with_suffix(".building.sqlite")
    stage.unlink(missing_ok=True)
    if dest.exists():
        # SQLite backup API handles a live source safely, unlike bare copyfile().
        with sqlite3.connect(str(dest)) as source, sqlite3.connect(str(stage)) as out:
            source.backup(out)
    count = 0
    try:
        with sqlite3.connect(str(stage)) as conn:
            init_db(conn)
            known = set(conn.execute(
                'SELECT dataset,commit_hash,refit_schedule,reentry_rule,allocation FROM runs'))
            for sha in shas:
                for dataset, rules in (("rolling_sa", ("A_never",)), ("reentry_2d", RULES)):
                    for schedule in SCHEDULES:
                        for rule in rules:
                            for alloc in PRIORS:
                                key = (dataset, sha, schedule, rule, alloc)
                                if key in known:
                                    continue
                                csv_path, last, week, stamp = index_metadata(
                                    ROOT, sha, dataset, schedule, rule, alloc)
                                n, payload = read_forecast_payload(csv_path)
                                conn.execute('''INSERT INTO runs (
                                     dataset,forecast_week_end,last_completed_week_end,
                                     snapshot_timestamp,commit_hash,refit_schedule,reentry_rule,
                                     allocation,county_count,payload)
                                     VALUES (?,?,?,?,?,?,?,?,?,?)''',
                                     (dataset, week, last, stamp, sha, schedule, rule, alloc, n, payload))
                                count += 1
            errors = conn.execute('PRAGMA integrity_check').fetchone()[0]
            if errors != "ok":
                raise ValueError("SQLite integrity check failed: " + str(errors))
            conn.commit()
        os.replace(stage, dest)
    except Exception:
        stage.unlink(missing_ok=True)
        raise
    log(f"SQLite updated: {dest}, {count} new scenario rows")
    return dest


def build_dashboard(db):
    script = CODE / DASHBOARD_SCRIPT
    spec = importlib.util.spec_from_file_location("measles_dashboard_generator", script)
    if spec is None or spec.loader is None:
        raise ImportError(str(script))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    DASHBOARD_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temp = DASHBOARD_OUTPUT.with_name(DASHBOARD_OUTPUT.stem + ".building.html")
    temp.unlink(missing_ok=True)
    try:
        module.DB_PATH = str(db)
        module.COUNTIES_PATH = str(locate_counties())
        module.OUTPUT_PATH = str(temp)
        # The latest-default version is deliberately used unchanged: Alaska,
        # colour rules, scenario controls, and startup at latest date remain.
        generated = Path(module.build())
        if generated != temp or generated.stat().st_size < 50_000:
            raise ValueError("HTML generation did not produce a valid-looking file")
        with generated.open("rb") as file:
            if not file.read(40).startswith(b"<!doctype html>"):
                raise ValueError("Generated file does not start with HTML doctype")
        os.replace(generated, DASHBOARD_OUTPUT)
    finally:
        temp.unlink(missing_ok=True)
    log("New shareable HTML: " + str(DASHBOARD_OUTPUT))


def check_and_update():
    verify_project()
    names, rows, known = existing_manifest()
    log(f"Checking JHU GitHub file history; {len(known)} existing snapshots")
    unseen = commits_since_local(known)
    log(f"Found {len(unseen)} new JHU file revision(s)")
    additions = []
    for item in reversed(unseen):  # chronological downloads and manifest additions
        additions.append((item, download_commit_csv(item)))
    shas = [item["commit_hash"] for item in reversed(unseen)]

    state = load_state()
    # Resume a failed earlier pipeline run even if all snapshots were already
    # archived on the previous attempt. The state only marks COMPLETE builds.
    pending = list(dict.fromkeys(state.get("pending_shas", []) + shas))
    if not pending:
        log("No new JHU snapshot; nothing to refit. Existing dashboard untouched.")
        return
    # Persist retry state BEFORE recording a new SHA in the manifest. That way
    # an interruption cannot make an unprocessed download look up-to-date.
    state["pending_shas"] = pending
    state["last_check_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    save_state(state)
    update_manifest(names, rows, additions)
    log(f"Processing {len(pending)} snapshot(s); previous HTML retained until success")

    # Build timestamp/Friday inputs from the JHU manifest directly; no baseline
    # JHU replay, synthetic pre-archive simulation, or paper evaluation.
    run_pending_forecasts("original", pending)
    run_pending_forecasts("reentry", pending)
    verify_new_forecasts(pending)
    db = update_sqlite(pending)
    build_dashboard(db)
    state = load_state()
    state["pending_shas"] = []
    state["last_success_shas"] = pending
    state["last_success_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    state["last_html"] = str(DASHBOARD_OUTPUT)
    save_state(state)
    log("SUCCESS: JHU -> CSV -> model -> SQLite -> shareable HTML")


def ps_quote(s):
    return "'" + str(s).replace("'", "''") + "'"


def install_schedule():
    if os.name != "nt":
        raise RuntimeError("Task Scheduler installation requires Windows")
    script = Path(__file__).resolve()
    if script.parent.resolve() != CODE.resolve():
        raise ValueError("SAVE THIS SCRIPT into " + str(CODE) +
                         " before installing; currently it is at " + str(script))
    verify_project()
    # PowerShell creates a LOCAL machine scheduled task. Does not rely on the
    # broken 'python' launcher on PATH, and starts with the Spyder interpreter.
    powershell = (
        "$ErrorActionPreference = 'Stop'; "
        "$action = New-ScheduledTaskAction -Execute " + ps_quote(sys.executable) +
        " -Argument " + ps_quote('"' + str(script) + '" --run') +
        " -WorkingDirectory " + ps_quote(str(ROOT)) + "; "
        "$trigger = New-ScheduledTaskTrigger -Daily -At " + ps_quote(DAILY_TIME) + "; "
        "$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable "
        " -ExecutionTimeLimit (New-TimeSpan -Hours 12); "
        "Register-ScheduledTask -TaskName " + ps_quote(TASK_NAME) +
        " -Action $action -Trigger $trigger -Settings $settings "
        " -Description 'Check JHU county snapshots then build new MeaslesUS HTML' -Force "
        " | Out-Null; "
        "Write-Output 'SCHEDULE INSTALLED'"
    )
    log("Installing Windows task at " + DAILY_TIME + " local time")
    p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive",
                        "-ExecutionPolicy", "Bypass", "-Command", powershell],
                       text=True, capture_output=True)
    if p.returncode:
        raise RuntimeError("Windows Task Scheduler rejected the installation:\n" +
                           (p.stderr or p.stdout) + "\nYou can run the script with --run immediately.")
    log("Daily task installed. Spyder Python: " + sys.executable)
    log("Schedule: " + DAILY_TIME + " local time. The PC must be powered on and have internet access.")


def uninstall_schedule():
    subprocess.run(["schtasks", "/Delete", "/TN", TASK_NAME, "/F"], check=True)
    log("Removed the Windows scheduled task")


def scheduled_run():
    LOGS.mkdir(parents=True, exist_ok=True)
    logfile = LOGS / ("daily_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ".log")

    class Tee:
        def __init__(self, first, other):
            self.first, self.other = first, other
        def write(self, s):
            self.first.write(s); self.first.flush()
            self.other.write(s); self.other.flush()
        def flush(self):
            self.first.flush(); self.other.flush()

    with logfile.open("w", encoding="utf-8") as capture:
        original_stdout, original_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(original_stdout, capture), Tee(original_stderr, capture)
        try:
            log("Automation log: " + str(logfile))
            check_and_update()
        finally:
            sys.stdout, sys.stderr = original_stdout, original_stderr


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forecast-stage",choices=["original","reentry"],help=argparse.SUPPRESS)
    ap.add_argument("--shas-file",type=Path,help=argparse.SUPPRESS)
    ap.add_argument("--run", action="store_true", help="Check JHU and update the dashboard now")
    ap.add_argument("--install", action="store_true", help="Register 9AM Windows scheduled task")
    ap.add_argument("--uninstall", action="store_true", help="Remove scheduled task")
    args, _ = ap.parse_known_args()
    if args.forecast_stage:
        if not args.shas_file:
            ap.error("--forecast-stage requires --shas-file")
        _forecast_stage(args.forecast_stage,json.loads(args.shas_file.read_text(encoding="utf-8")))
    elif args.uninstall:
        uninstall_schedule()
    elif args.run:
        scheduled_run()
    else:
        install_schedule()
        if RUN_NOW_WHEN_F5:
            scheduled_run()


if __name__ == "__main__":
    main()
