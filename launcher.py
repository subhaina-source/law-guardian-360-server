"""Runs BOTH Law Guardian 360 backends in one always-on server (Render free web service).

    https://<server>/          -> full version (937 laws)
    https://<server>/phase1/   -> FYP Phase 1 (14 laws)

The server only holds this launcher. Each backend's code, law data, settings (.env) and database
live in a PRIVATE Hugging Face dataset, so they stay private and survive restarts:

1. On start: download backend.tar.gz and db/lawguardian.db from each app's dataset.
2. While running: every BACKUP_MINUTES, if a database changed, upload a consistent copy back.
3. On shutdown (redeploy or restart): upload a last copy.
4. Keep-awake: pings its own public address every few minutes, because free Render servers go
   to sleep after 15 minutes without visitors (one server running all month fits the free hours).

Environment: HF_TOKEN (write access to the datasets), FULL_DATA_REPO, PHASE1_DATA_REPO,
optional BACKUP_MINUTES (default 15), KEEP_AWAKE_MINUTES (default 10), PORT (set by Render).
"""
from __future__ import annotations

import importlib
import logging
import os
import shutil
import sqlite3
import sys
import tarfile
import threading
import time
import urllib.request
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("launcher")

TOKEN = os.environ["HF_TOKEN"]
PORT = int(os.getenv("PORT", "10000"))
BACKUP_SECONDS = int(os.getenv("BACKUP_MINUTES", "15")) * 60
KEEP_AWAKE_SECONDS = int(os.getenv("KEEP_AWAKE_MINUTES", "10")) * 60
SQUASH_SECONDS = 24 * 3600  # keep the private datasets small: squash their history once a day
WORK = Path(os.getenv("WORK_DIR", str(Path.home() / "work")))
DB_IN_REPO = "db/lawguardian.db"

api = HfApi(token=TOKEN)


class Backend:
    """One backend: where it comes from, where it is unpacked, and its database backups."""

    def __init__(self, key: str, repo: str, package: str, mount: str) -> None:
        self.key, self.repo, self.package, self.mount = key, repo, package, mount
        self.root = WORK / key / "backend"  # becomes the backend's BASE_DIR
        self.db = self.root / "lawguardian.db"
        self.lock = threading.Lock()
        self.seen: int | None = None
        self._conn: sqlite3.Connection | None = None

    def fetch(self) -> None:
        shutil.rmtree(self.root.parent, ignore_errors=True)
        self.root.parent.mkdir(parents=True, exist_ok=True)
        archive = hf_hub_download(self.repo, "backend.tar.gz", repo_type="dataset", token=TOKEN, force_download=True)
        with tarfile.open(archive) as tar:
            tar.extractall(self.root.parent, filter="data")
        if self.package != "app":  # two backends both call their package "app": rename one
            (self.root / "app").rename(self.root / self.package)
        try:
            saved = hf_hub_download(self.repo, DB_IN_REPO, repo_type="dataset", token=TOKEN, force_download=True)
            shutil.copyfile(saved, self.db)
            log.info("%s: restored the database (%.1f MB)", self.key, self.db.stat().st_size / 1e6)
        except EntryNotFoundError:
            log.info("%s: no saved database yet, the backend will create one", self.key)
        self.seen = self.version()

    def version(self) -> int | None:
        if not self.db.exists():
            return None
        if self._conn is None:
            self._conn = sqlite3.connect(self.db, check_same_thread=False)
        return self._conn.execute("PRAGMA data_version").fetchone()[0]

    def changed(self) -> bool:
        v = self.version()
        if v is None or v == self.seen:
            return False
        self.seen = v  # also true when the database was first created after start
        return True

    def upload(self, reason: str) -> None:
        """Upload a consistent copy of the live database (SQLite backup API, safe while writing)."""
        if not self.db.exists():
            return
        with self.lock:
            snap = self.root.parent / "snapshot.db"
            src, dst = sqlite3.connect(self.db), sqlite3.connect(snap)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
            api.upload_file(
                path_or_fileobj=str(snap), path_in_repo=DB_IN_REPO, repo_id=self.repo,
                repo_type="dataset", commit_message=f"Database backup ({reason})",
            )
            snap.unlink(missing_ok=True)
            log.info("%s: database backed up (%s)", self.key, reason)

    def load(self):
        sys.path.insert(0, str(self.root))
        return importlib.import_module(f"{self.package}.main").app


BACKENDS = [
    Backend("full", os.environ["FULL_DATA_REPO"], "app", "/"),
    Backend("phase1", os.environ["PHASE1_DATA_REPO"], "phase1_app", "/phase1"),
]


def backup_loop() -> None:
    last_squash = time.monotonic()
    while True:
        time.sleep(BACKUP_SECONDS)
        squash = time.monotonic() - last_squash > SQUASH_SECONDS
        for b in BACKENDS:
            try:
                if b.changed():
                    b.upload("every few minutes")
                if squash:
                    api.super_squash_history(repo_id=b.repo, repo_type="dataset")
            except Exception as exc:  # noqa: BLE001 - never stop backing up
                log.warning("%s: backup failed, will retry: %s", b.key, exc)
        if squash:
            last_squash = time.monotonic()


def keep_awake_loop() -> None:
    url = os.getenv("RENDER_EXTERNAL_URL")
    if not url:
        return
    while True:
        time.sleep(KEEP_AWAKE_SECONDS)
        for path in ("/api/health", "/phase1/api/health"):
            try:
                urllib.request.urlopen(url.rstrip("/") + path, timeout=60).read()
            except Exception as exc:  # noqa: BLE001
                log.warning("Keep-awake ping %s failed: %s", path, exc)


def build_app():
    """The full version answers at /, Phase 1 is mounted at /phase1. Both start-up routines run."""
    apps = {b.key: b.load() for b in BACKENDS}
    main, phase1 = apps["full"], apps["phase1"]
    main_lifespan = main.router.lifespan_context
    phase1_lifespan = phase1.router.lifespan_context

    @asynccontextmanager
    async def both(_app):
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(main_lifespan(main))
            await stack.enter_async_context(phase1_lifespan(phase1))
            yield

    main.router.lifespan_context = both
    main.mount("/phase1", phase1)
    return main


def main() -> None:
    for b in BACKENDS:
        b.fetch()
    shutil.rmtree(Path.home() / ".cache" / "huggingface", ignore_errors=True)  # free the disk
    app = build_app()
    threading.Thread(target=backup_loop, daemon=True, name="backup").start()
    threading.Thread(target=keep_awake_loop, daemon=True, name="keep-awake").start()

    import uvicorn

    config = uvicorn.Config(app, host="0.0.0.0", port=PORT, proxy_headers=True, forwarded_allow_ips="*")
    try:
        uvicorn.Server(config).run()
    finally:
        for b in BACKENDS:
            try:
                b.upload("shutdown")
            except Exception as exc:  # noqa: BLE001
                log.warning("%s: final backup failed: %s", b.key, exc)


if __name__ == "__main__":
    main()
