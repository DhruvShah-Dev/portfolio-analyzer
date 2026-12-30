"""Runs the daily update by itself; Windows Task Scheduler starts it (see schedule.ps1).
  python scripts/auto.py main    after the close: waits until Yahoo has the day, then runs daily.py
  python scripts/auto.py check   before the next opening: runs daily.py again only if prices were missing, incomplete or changed; never waits for Yahoo
Everything is written to data/auto.log. A Windows notification appears only when something needs attention."""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
import yfinance as yf
from upa import config as C, data as D

NAME = "US portfolio analyzer"
READY = 0.98                                         # share of stocks that must have the new day
TRIES, WAIT = 5, 30 * 60                             # the first look, then up to 4 more, half an hour apart
STATE, LOG_FILE = C.DATA / "auto.json", C.DATA / "auto.log"
LOCK = Path(tempfile.gettempdir()) / "portfolio-auto.lock"      # shared by the US and India projects, so only one runs at a time


def say(*x) -> None:
    line = f"{pd.Timestamp.now():%Y-%m-%d %H:%M} " + " ".join(map(str, x))
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    if sys.stdout:
        print(line, flush=True)


def notify(text: str) -> None:
    say("NOTIFICATION:", text)
    ps = ("[void][Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,ContentType=WindowsRuntime];"
          "$x=[Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent(1);$t=$x.GetElementsByTagName('text');"
          "[void]$t.Item(0).AppendChild($x.CreateTextNode($env:T1));[void]$t.Item(1).AppendChild($x.CreateTextNode($env:T2));"
          "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe').Show([Windows.UI.Notifications.ToastNotification]::new($x))")
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], env=os.environ | {"T1": NAME, "T2": text}, timeout=60, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        pass


def lock(wait: float = 3 * 3600):
    """The open file while we may run, or None. Windows frees the lock by itself when a run ends or crashes."""
    import msvcrt
    f, end = open(LOCK, "a+"), time.time() + wait
    while True:
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            return f
        except OSError:
            if time.time() >= end:
                f.close()
                return None
            time.sleep(min(20, wait or 1))


def state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def yahoo_now() -> pd.DataFrame:
    """The last days of daily closing prices as Yahoo shows them now, one column per stock we have."""
    t = list(D.load("close").columns)
    parts = [yf.download(t[i:i + 100], period="5d", auto_adjust=True, progress=False, threads=True) for i in range(0, len(t), 100)]
    parts = [p["Close"] for p in parts if p is not None and len(p)]
    c = pd.concat(parts, axis=1).reindex(columns=t) if parts else pd.DataFrame(columns=t)
    c.index = pd.DatetimeIndex(c.index).tz_localize(None)
    return c


def share(now: pd.DataFrame, day: pd.Timestamp) -> float:
    return float(now.loc[day].notna().mean()) if day in now.index else 0.0


def changed(now: pd.DataFrame, saved: pd.DataFrame, day: pd.Timestamp) -> float:
    """Share of stocks whose closing price that day is now more than 0.1% different from the saved one."""
    if day not in now.index or day not in saved.index:
        return 0.0
    gap = (now.loc[day] / saved.loc[day] - 1).abs().dropna()
    return float((gap > 0.001).mean()) if len(gap) else 0.0


def needed(day, saved_day, ready: float, before: dict, moved: float) -> str:
    """Why the update should run, or "" when the saved prices are complete."""
    if saved_day < day:
        return "new day"
    if before.get("day") == str(day.date()) and before.get("share", 1) < READY and ready > before["share"] + .001:
        return "more stocks have prices now"
    return "prices were corrected" if moved > .02 else ""


def run_daily() -> bool:
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        exe = str(Path(sys.executable).with_name("python.exe")) if sys.executable.lower().endswith("pythonw.exe") else sys.executable
        return subprocess.run([exe, "-u", str(ROOT / "scripts/daily.py")], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode == 0


def main(mode: str) -> int:
    say(f"--- {mode}")
    ready = 0.0
    for i in range(TRIES):
        last_try = i == TRIES - 1
        held = lock()
        if held is None:
            notify("Not updated: another update was still running.")
            return 1
        try:
            sessions = D.recent_sessions()
            if len(sessions) == 0:
                raise ValueError("Yahoo did not answer")
            day, saved_day = sessions[-1], D.last_data_date()
            now = yahoo_now()
            ready = share(now, day)
            why = needed(day, saved_day, ready, state(), changed(now, D.load("close"), day))
            say(f"last trading day {day.date()}, saved up to {saved_day.date()}, Yahoo has {ready:.1%} of stocks: {why or 'nothing to do'}")
            if not why:
                return 0
            if ready >= READY or last_try or mode == "check" or why != "new day":
                if run_daily() and D.last_data_date() >= day:
                    STATE.write_text(json.dumps({"day": str(day.date()), "share": ready, "ran": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}", "mode": mode}), encoding="utf-8")
                    say("updated" + ("" if ready >= READY else ", partly from hourly prices"))
                    return 0
                say("the update did not finish")
        except Exception as e:                       # no internet, Yahoo down: try again later
            say(f"{type(e).__name__}: {e}")
        finally:
            held.close()
        if not last_try:
            time.sleep(WAIT)
    notify(f"Not updated. The app still shows {D.last_data_date():%d %b}. Details: data/auto.log")
    return 1


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("main", "check"):
        sys.exit(__doc__)
    if LOG_FILE.exists() and LOG_FILE.stat().st_size > 2_000_000:
        LOG_FILE.replace(LOG_FILE.with_suffix(".old.log"))
    sys.exit(main(sys.argv[1]))
