"""Public CLIs; scientific checks are performed by the platform."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
import os
import sys
import tempfile
import zipfile

import httpx
import typer
import yaml

from climbench_submit.client import (
    METADATA_FIELDS,
    REMOVED_FIELDS,
    _api_error,
    _optional_prompt,
    _submission_metadata,
)
from climbench_submit.metadata import load_runtime_metadata

submit_app = typer.Typer(help="Submit model predictions to ClimBench.")
metadata_app = typer.Typer(help="Export local W&B/MLflow training metadata as YAML.")
SIGN_BATCH = 200
PUT_ATTEMPTS = 3


@contextmanager
def prediction_upload(path: Path):
    path = path.expanduser()
    if path.is_dir():
        if path.suffix.lower() != ".zarr":
            raise ValueError("Prediction directories must end in .zarr.")
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / f"{path.name}.zip"
            with zipfile.ZipFile(
                archive, "w", compression=zipfile.ZIP_STORED
            ) as output:
                for item in sorted(path.rglob("*")):
                    if item.is_symlink():
                        raise ValueError(
                            "Zarr directories must not contain symbolic links."
                        )
                    if item.is_file():
                        output.write(item, item.relative_to(path.parent))
            yield archive
    else:
        if not path.is_file() or path.suffix.lower() not in {".nc", ".netcdf", ".zip"}:
            raise ValueError(
                "Choose an existing NetCDF file, Zarr ZIP, or .zarr directory."
            )
        yield path


def _size(count: int) -> str:
    if count < 1024:
        return f"{count} B"
    value = count / 1024
    for unit in ("KB", "MB"):
        if value < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


class _ProgressReader:
    """Pass an upload file to httpx and report every chunk it reads."""

    def __init__(self, file, advance):
        self._file = file
        self._advance = advance

    def read(self, size: int = -1) -> bytes:
        chunk = self._file.read(size)
        self._advance(len(chunk))
        return chunk

    def __getattr__(self, name):
        # httpx sizes the request through fileno() and rewinds with seek().
        return getattr(self._file, name)


@contextmanager
def upload_progress(total: int):
    """Yield a callback that advances a byte progress bar for the request body."""

    sent = 0

    def status(_item) -> str:
        text = f"{_size(sent)}/{_size(total)}"
        # The platform validates synchronously, so the response lags the last byte.
        return f"{text}, waiting for platform validation" if sent >= total else text

    with typer.progressbar(
        length=max(total, 1), label="Uploading", item_show_func=status, file=sys.stderr
    ) as bar:

        def advance(count: int) -> None:
            nonlocal sent
            sent += count
            # Older click only takes n_steps; status() reads ``sent`` itself.
            bar.update(count)

        yield advance


def direct_upload(
    client: httpx.Client,
    base: str,
    headers: dict,
    task_id: str,
    files: dict[str, Path],
    advance,
) -> str | None:
    """Upload files straight to object storage, as the browser does.

    Large bodies never pass the platform's reverse proxy. Returns the completed
    ``direct_upload`` token, or None when the platform has no object storage.
    ``advance`` receives the size of every stored part.
    """

    def post(step: str, payload: dict) -> dict:
        response = client.post(
            f"{base}/api/v1/uploads/{step}/", headers=headers, json=payload
        )
        if response.status_code != 200:
            raise ValueError(f"Upload failed: {_api_error(response)}")
        return response.json()

    response = client.post(
        f"{base}/api/v1/uploads/start/",
        headers=headers,
        json={
            "task": task_id,
            "items": {
                role: {"name": path.name, "size": path.stat().st_size}
                for role, path in files.items()
            },
        },
    )
    # Older platforms (404) or local artifact storage (409) take multipart uploads.
    if response.status_code in (404, 409):
        return None
    if response.status_code != 200:
        raise ValueError(f"Upload failed: {_api_error(response)}")
    started = response.json()
    token, part_size = started["token"], started["part_size"]
    jobs = [
        (role, part)
        for role in files
        for part in range(1, started["items"][role]["parts"] + 1)
    ]
    etags: dict[str, list[dict]] = {}
    for offset in range(0, len(jobs), SIGN_BATCH):
        batch = jobs[offset : offset + SIGN_BATCH]
        # Sign lazily per batch so presigned URLs do not expire during long uploads.
        urls = post(
            "sign",
            {"token": token, "requests": [{"role": r, "part": p} for r, p in batch]},
        )["urls"]
        for (role, part), url in zip(batch, urls):
            with files[role].open("rb") as handle:
                handle.seek((part - 1) * part_size)
                chunk = handle.read(part_size)
            for attempt in range(1, PUT_ATTEMPTS + 1):
                try:
                    put = client.put(url, content=chunk)
                    if put.status_code < 300:
                        break
                    error = f"Storage rejected an upload part (HTTP {put.status_code})."
                except httpx.RequestError as exc:
                    error = f"The connection to the storage service failed: {exc}"
                if attempt == PUT_ATTEMPTS:
                    raise ValueError(error)
                url = post(
                    "sign", {"token": token, "requests": [{"role": role, "part": part}]}
                )["urls"][0]
            etags.setdefault(role, []).append(
                {"part": part, "etag": put.headers.get("ETag")}
            )
            # Count a part once it is stored, so retried parts are not counted twice.
            advance(len(chunk))
    return post("complete", {"token": token, "parts": etags})["token"]


def load_prefill(path: Path | None) -> dict:
    """Read submission metadata answers to reuse across submissions."""

    if path is None:
        return {}
    try:
        prefill = yaml.safe_load(path.expanduser().read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise typer.BadParameter(f"Cannot read prefill file: {exc}") from exc
    if not isinstance(prefill, dict):
        raise typer.BadParameter("Prefill file must contain a YAML mapping.")
    allowed = (*METADATA_FIELDS, "runtime_metadata")
    removed = sorted(set(prefill) & set(REMOVED_FIELDS), key=str)
    if removed:
        typer.echo(f"Warning: ignoring prefill fields no longer used: {', '.join(removed)}.")
        prefill = {key: value for key, value in prefill.items() if key not in REMOVED_FIELDS}
    unknown = sorted(set(prefill) - set(allowed), key=str)
    if unknown:
        raise typer.BadParameter(
            f"Unknown prefill fields: {', '.join(map(str, unknown))}. "
            f"Allowed: {', '.join(allowed)}."
        )
    return prefill


@submit_app.command()
def submit(
    platform_url: str | None = typer.Option(None, "--platform-url"),
    prefill_path: Path | None = typer.Option(
        None,
        "--prefill",
        dir_okay=False,
        help="YAML file with submission metadata answers; only missing ones are asked.",
    ),
):
    prefill = load_prefill(prefill_path)
    base = (
        platform_url
        or os.environ.get("CLIMBENCH_PLATFORM_URL")
        or "http://localhost:8000"
    ).rstrip("/")
    # Credentials may come from the environment for repeated submissions; they are
    # never read from files and stay in memory.
    email = os.environ.get("CLIMBENCH_EMAIL", "").strip()
    if email:
        typer.echo(f"Email address: {email}")
    else:
        email = typer.prompt("Email address").strip()
    password = os.environ.get("CLIMBENCH_PASSWORD")
    if password:
        typer.echo("Password: read from CLIMBENCH_PASSWORD")
    else:
        password = typer.prompt("Password", hide_input=True)
    try:
        # Large uploads and synchronous validation can exceed the old five-minute timeout.
        with httpx.Client(timeout=httpx.Timeout(None, connect=15.0)) as client:
            response = client.post(
                f"{base}/api/v1/auth/login/",
                json={"email": email, "password": password},
            )
            if response.status_code != 200:
                raise ValueError(f"Login failed: {_api_error(response)}")
            login = response.json()
            token = login.get("access")
            if not token:
                raise ValueError(
                    "Login failed: platform did not return an access token."
                )
            headers = {"Authorization": f"Bearer {token}"}
            response = client.get(f"{base}/api/v1/tasks/", headers=headers)
            if response.status_code != 200:
                raise ValueError(_api_error(response))
            tasks = response.json()
            if not isinstance(tasks, list) or not tasks:
                raise ValueError("No active benchmark tasks are available.")
            for number, task in enumerate(tasks, 1):
                typer.echo(
                    f"{number}. {task['name']} ({task['task_id']}:{task['version']})"
                )
            choice = typer.prompt("Task number", type=int)
            if not 1 <= choice <= len(tasks):
                raise ValueError("Task number is outside the displayed list.")
            task = tasks[choice - 1]
            prediction = Path(typer.prompt("Path to model output"))
            compressed = None
            if task["task_family"] == "compression":
                compressed = Path(
                    typer.prompt("Path to compressed artifact")
                ).expanduser()
            if "runtime_metadata" in prefill:
                runtime_path = str(prefill["runtime_metadata"] or "").strip()
                typer.echo(f"Path to training/runtime YAML: {runtime_path}")
            else:
                runtime_path = _optional_prompt("Path to training/runtime YAML")
            metadata = _submission_metadata(login.get("user") or {}, prefill)
            metadata["selected_task"] = task["id"]
            # Same confirmation as the web form's checkbox; the platform records the acceptance.
            if not typer.confirm(
                "Submit predictions for evaluation? (I confirm that I have the right to submit this "
                "material and that the information provided is accurate to the best of my knowledge. "
                f"I accept the climbench Submission Terms ({base}/terms/) and have read the Privacy "
                f"Notice ({base}/privacy/).)",
                default=False,
            ):
                typer.echo("Submission cancelled.")
                return
            metadata["accept_terms"] = "on"
            runtime = Path(runtime_path).expanduser() if runtime_path else None
            for path in (compressed, runtime):
                if path is not None and not path.is_file():
                    raise ValueError(f"File does not exist: {path}")
            with ExitStack() as stack:
                prediction = stack.enter_context(prediction_upload(prediction))
                uploads = {"prediction": prediction}
                if compressed is not None:
                    uploads["compressed"] = compressed
                # One bar covers storage parts and the submission request alike.
                total = sum(
                    path.stat().st_size
                    for path in (*uploads.values(), runtime)
                    if path is not None
                )
                advance = stack.enter_context(upload_progress(total))
                token = direct_upload(client, base, headers, task["id"], uploads, advance)
                if token:
                    metadata["direct_upload"] = token
                    uploads = {}
                if runtime is not None:
                    uploads["runtime_metadata"] = runtime
                files = {
                    f"{role}_file": (
                        path.name,
                        _ProgressReader(stack.enter_context(path.open("rb")), advance),
                        "application/octet-stream",
                    )
                    for role, path in uploads.items()
                }
                response = client.post(
                    f"{base}/api/v1/submissions/",
                    headers=headers,
                    data=metadata,
                    files=files or None,
                )
            if response.status_code != 201:
                raise ValueError(f"Submission failed: {_api_error(response)}")
            payload = response.json()
            typer.echo(f"Submission created: {payload['id']} ({payload['status']}).")
            for warning in payload.get("validation_warnings", []):
                typer.echo(f"Deferred: {warning}")
            if payload.get("detail_url"):
                typer.echo(f"View submission: {payload['detail_url']}")
    except (httpx.RequestError, ValueError, OSError, KeyError, AttributeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


@metadata_app.command()
def export(
    source: Path = typer.Option(..., "--source", exists=True, file_okay=False),
    output: Path = typer.Option(..., "--output"),
    source_kind: str | None = typer.Option(
        None,
        "--source-kind",
        help="wandb_local or mlflow_local; inferred when omitted.",
    ),
):
    try:
        if source_kind not in {None, "wandb_local", "mlflow_local"}:
            raise ValueError("Source kind must be wandb_local or mlflow_local.")
        metadata = load_runtime_metadata(source, source_kind)
        output = output.expanduser()
        # Exclusive creation avoids destroying an existing hand-edited export.
        with output.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(
                metadata.model_dump(mode="json", exclude_none=True),
                handle,
                sort_keys=False,
            )
    except (ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Wrote training metadata: {output}")
