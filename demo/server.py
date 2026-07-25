"""FastAPI server for the local BootSPARQL workbench."""

from __future__ import annotations

import argparse
import inspect
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import services


STATIC_DIR = Path(__file__).resolve().parent / "static"


class JobStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._active_locks: set[str] = set()

    def submit(self, kind: str, fn: Callable[..., Any], lock_key: str = "", **kwargs: Any) -> dict:
        job_id = uuid.uuid4().hex[:12]
        now = time.time()
        record = {
            "id": job_id,
            "kind": kind,
            "status": "queued",
            "created_at": now,
            "updated_at": now,
            "phase": "queued",
            "message": "Queued job",
            "events": [],
            "result": None,
            "error": "",
        }
        with self._lock:
            if lock_key and lock_key in self._active_locks:
                raise JobBusyError(f"A live job is already running for {lock_key}")
            self._jobs[job_id] = record
            if lock_key:
                self._active_locks.add(lock_key)

        def progress(phase: str, message: str, details: dict[str, Any] | None = None) -> None:
            event = {
                "phase": str(phase),
                "message": str(message),
                "at": time.time(),
                "details": details or {},
            }
            with self._lock:
                current = self._jobs[job_id]
                events = list(current.get("events") or [])
                events.append(event)
                current.update({
                    "phase": event["phase"],
                    "message": event["message"],
                    "events": events[-40:],
                    "updated_at": time.time(),
                })

        def runner() -> None:
            self._update(job_id, status="running", phase="starting", message="Starting job")
            try:
                call_kwargs = dict(kwargs)
                if "progress" in inspect.signature(fn).parameters:
                    call_kwargs["progress"] = progress
                progress("starting", "Starting job")
                result = fn(**call_kwargs)
            except Exception as exc:
                self._update(job_id, status="failed", phase="failed", message=str(exc), error=str(exc))
                self._release_lock(lock_key)
                return
            self._update(job_id, status="succeeded", phase="complete", message="Job complete", result=result)
            self._release_lock(lock_key)

        threading.Thread(target=runner, daemon=True).start()
        return record

    def get(self, job_id: str) -> dict:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            return dict(record)

    def _update(self, job_id: str, **updates: Any) -> None:
        with self._lock:
            record = self._jobs[job_id]
            record.update(updates)
            record["updated_at"] = time.time()

    def _release_lock(self, lock_key: str) -> None:
        if not lock_key:
            return
        with self._lock:
            self._active_locks.discard(lock_key)


class JobBusyError(RuntimeError):
    """A local cache-mutating job is already running for this dataset/scope."""


jobs = JobStore()
app = FastAPI(title="BootSPARQL")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def no_cache_static_assets(request: Request, call_next: Callable[..., Any]) -> Any:
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def bool_payload(payload: dict, key: str, default: bool = False) -> bool:
    value = payload.get(key, default)
    return bool(value)


def default_dataset_name() -> str:
    datasets = services.discover_datasets()
    if not datasets:
        raise HTTPException(status_code=400, detail="No endpoint dataset configuration found")
    return str(datasets[0]["name"])


def dataset_scope_from_payload(payload: dict) -> tuple[str, str]:
    dataset = str(payload.get("dataset") or default_dataset_name())
    scope = str(payload.get("scope") or services.DEFAULT_SCOPE)
    try:
        services.validate_dataset_scope(services.ROOT, dataset, scope)
    except services.DemoInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return dataset, scope


def submit_job(kind: str, fn: Callable[..., Any], lock_key: str = "", **kwargs: Any) -> dict:
    try:
        return jobs.submit(kind, fn, lock_key=lock_key, **kwargs)
    except JobBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "openrouter_available": services.openrouter_available(),
    }


@app.get("/api/datasets")
def api_datasets() -> dict:
    return {
        "datasets": services.discover_datasets(),
        "openrouter_available": services.openrouter_available(),
    }


@app.get("/api/session")
def api_session(dataset: str = "", scope: str = services.DEFAULT_SCOPE) -> dict:
    dataset = dataset or default_dataset_name()
    try:
        services.validate_dataset_scope(services.ROOT, dataset, scope)
        return services.load_session_payload(dataset=dataset, scope=scope)
    except services.DemoInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except services.DemoError as exc:
        raise HTTPException(
            status_code=404,
            detail={
                "message": str(exc),
                "setup_commands": [
                    f"python3 import_examples.py --dataset {dataset} "
                    f"--source datasets/{dataset}/examples/spex",
                    f"python3 bootstrap_endpoint_kg.py --dataset {dataset} "
                    "--checkpoint-every 10",
                ],
            },
        ) from exc


@app.post("/api/jobs/expand")
def api_expand(payload: dict) -> dict:
    dataset, scope = dataset_scope_from_payload(payload)
    seed_entities = payload.get("seed_entities") or []
    if not isinstance(seed_entities, list):
        raise HTTPException(status_code=400, detail="seed_entities must be a list")
    persist = bool_payload(payload, "persist", False)
    job = submit_job(
        "expand",
        services.expand_seed_entities,
        lock_key=f"{dataset}:{scope}" if persist else "",
        dataset=dataset,
        scope=scope,
        endpoint=str(payload.get("endpoint") or ""),
        seed_entities=[str(v) for v in seed_entities],
        persist=persist,
        timeout=int(payload.get("timeout") or 30),
        per_seed_entity_limit=int(payload.get("per_seed_entity_limit") or 40),
    )
    return {"job": job}


@app.post("/api/jobs/validate")
def api_validate(payload: dict) -> dict:
    sparql = str(payload.get("sparql") or "")
    endpoint = str(payload.get("endpoint") or "")
    if not endpoint:
        dataset, scope = dataset_scope_from_payload(payload)
        cfg = services.load_dataset_config(services.ROOT, dataset)
        paths = services.scope_paths(services.ROOT, dataset, scope)
        endpoint = services.configured_endpoint(cfg) or services.endpoint_from_manifest(paths["manifest"])
    job = submit_job(
        "validate",
        services.validate_sparql,
        endpoint=endpoint,
        sparql=sparql,
        timeout=int(payload.get("timeout") or 30),
        row_limit=int(payload.get("row_limit") or 10),
    )
    return {"job": job}


@app.post("/api/jobs/generate-run")
def api_generate_run(payload: dict) -> dict:
    if not services.openrouter_api_key():
        raise HTTPException(status_code=400, detail="OpenRouter key missing")
    seed_entities = payload.get("seed_entities") or []
    example_ids = payload.get("example_ids") or []
    if not isinstance(seed_entities, list):
        raise HTTPException(status_code=400, detail="seed_entities must be a list")
    if not isinstance(example_ids, list):
        raise HTTPException(status_code=400, detail="example_ids must be a list")
    dataset, scope = dataset_scope_from_payload(payload)
    job = submit_job(
        "generate-run",
        services.generate_run,
        lock_key=f"{dataset}:{scope}",
        dataset=dataset,
        scope=scope,
        endpoint=str(payload.get("endpoint") or ""),
        seed_entities=[str(v) for v in seed_entities],
        example_ids=[str(v) for v in example_ids],
        persist=bool_payload(payload, "persist", True),
        model=str(payload.get("model") or services.DEFAULT_MODEL),
        timeout=int(payload.get("timeout") or 30),
        expansion_timeout=int(payload.get("expansion_timeout") or 6),
        endpoint_health_timeout=int(payload.get("endpoint_health_timeout") or 3),
        max_expansion_candidates=int(payload.get("max_expansion_candidates") or 4),
        per_seed_entity_limit=int(payload.get("per_seed_entity_limit") or 40),
        validation_limit=int(payload.get("validation_limit") or 10),
        judge_model=str(payload.get("judge_model") or ""),
    )
    return {"job": job}


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str) -> dict:
    try:
        return {"job": jobs.get(job_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local demo web server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    import uvicorn

    uvicorn.run("demo.server:app", host=args.host, port=args.port, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
