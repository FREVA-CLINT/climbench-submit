from contextlib import contextmanager
import json
import zipfile

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from climbench_submit import cli, client

runner = CliRunner()


@pytest.fixture(autouse=True)
def no_credential_env(monkeypatch):
    monkeypatch.delenv("CLIMBENCH_EMAIL", raising=False)
    monkeypatch.delenv("CLIMBENCH_PASSWORD", raising=False)


def test_credentials_from_environment(tmp_path, monkeypatch):
    def handle(request):
        assert json.loads(request.content) == {
            "email": "user@example.org",
            "password": "secret",
        }
        return httpx.Response(401, json={"detail": "Stop after login."})

    client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(cli.httpx, "Client", lambda **kwargs: client)
    monkeypatch.setenv("CLIMBENCH_EMAIL", "user@example.org")
    monkeypatch.setenv("CLIMBENCH_PASSWORD", "secret")
    result = runner.invoke(cli.submit_app, ["--platform-url", "https://example.org"])
    assert result.exit_code == 1 and "Stop after login." in result.output
    assert "Email address: user@example.org" in result.output
    assert "secret" not in result.output


def test_submission_auth_task_selection_and_upload(tmp_path, monkeypatch):
    prediction = tmp_path / "predictions.nc"
    prediction.write_bytes(b"model output")
    calls = []

    def handle(request):
        calls.append(request)
        if request.url.path.endswith("/auth/login/"):
            assert json.loads(request.content) == {
                "email": "user@example.org",
                "password": "secret",
            }
            return httpx.Response(200, json={"access": "private-token", "user": {}})
        assert request.headers["Authorization"] == "Bearer private-token"
        if request.method == "GET":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "task-uuid",
                        "task_id": "demo",
                        "version": "1",
                        "name": "Demo",
                        "task_family": "infilling",
                    }
                ],
            )
        if request.url.path.endswith("/uploads/start/"):
            return httpx.Response(409, json={"code": "direct_upload_unavailable"})
        body = request.read()
        # Progress wrapping must keep a sized (not chunked) request body.
        assert int(request.headers["Content-Length"]) == len(body)
        assert b'name="selected_task"' in body and b"task-uuid" in body
        assert b'name="prediction_file"' in body and b"model output" in body
        assert b"evaluation_result_netcdf_file" not in body
        assert b'name="accept_terms"' in body
        return httpx.Response(
            201,
            json={
                "id": "upload-uuid",
                "status": "submitted",
                "validation_warnings": ["Exact levels deferred."],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(cli.httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(
        cli,
        "_submission_metadata",
        lambda user, prefill: {
            "method_name": "Demo",
            "method_type": "baseline",
            "leakage_statement": "No leakage",
        },
    )
    result = runner.invoke(
        cli.submit_app,
        ["--platform-url", "https://example.org"],
        input=f"user@example.org\nsecret\n1\n{prediction}\n\ny\n",
    )
    assert result.exit_code == 0, result.output
    assert "upload-uuid" in result.output and "Exact levels deferred" in result.output
    assert "I accept the climbench Submission Terms (https://example.org/terms/)" in result.output
    assert "Privacy Notice (https://example.org/privacy/)" in result.output
    assert "private-token" not in result.output
    assert "Uploading" in result.output
    assert len(calls) == 4


def test_declining_the_terms_cancels_without_uploading(tmp_path, monkeypatch):
    prediction = tmp_path / "predictions.nc"
    prediction.write_bytes(b"model output")

    def handle(request):
        if request.url.path.endswith("/auth/login/"):
            return httpx.Response(200, json={"access": "private-token", "user": {}})
        assert request.method == "GET", "Nothing may be uploaded before the terms are accepted."
        return httpx.Response(
            200, json=[{"id": "task-uuid", "task_id": "demo", "version": "1", "name": "Demo", "task_family": "infilling"}]
        )

    client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(cli.httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(cli, "_submission_metadata", lambda user, prefill: {"method_name": "Demo"})
    # Pressing Enter does not accept: the default answer is no.
    result = runner.invoke(
        cli.submit_app,
        ["--platform-url", "https://example.org"],
        input=f"user@example.org\nsecret\n1\n{prediction}\n\n\n",
    )
    assert result.exit_code == 0, result.output
    assert "Submission cancelled." in result.output


def test_submission_uploads_directly_to_storage(tmp_path, monkeypatch):
    prediction = tmp_path / "predictions.nc"
    prediction.write_bytes(b"0123456789")
    stored = {}
    attempts = []

    def handle(request):
        path = request.url.path
        if request.url.host == "s3.test":
            assert "Authorization" not in request.headers
            attempts.append(path)
            if path == "/part2" and attempts.count(path) == 1:
                return httpx.Response(500)
            stored[path] = request.read()
            return httpx.Response(200, headers={"ETag": f'"{path}"'})
        if path.endswith("/auth/login/"):
            return httpx.Response(200, json={"access": "private-token", "user": {}})
        assert request.headers["Authorization"] == "Bearer private-token"
        if request.method == "GET":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "task-uuid",
                        "task_id": "demo",
                        "version": "1",
                        "name": "Demo",
                        "task_family": "infilling",
                    }
                ],
            )
        payload = json.loads(request.content) if path.count("/uploads/") else None
        if path.endswith("/uploads/start/"):
            assert payload == {
                "task": "task-uuid",
                "items": {"prediction": {"name": "predictions.nc", "size": 10}},
            }
            return httpx.Response(
                200,
                json={"token": "t1", "part_size": 4, "items": {"prediction": {"parts": 3}}},
            )
        if path.endswith("/uploads/sign/"):
            parts = [item["part"] for item in payload["requests"]]
            return httpx.Response(
                200, json={"urls": [f"https://s3.test/part{n}" for n in parts]}
            )
        if path.endswith("/uploads/complete/"):
            assert payload == {
                "token": "t1",
                "parts": {
                    "prediction": [
                        {"part": n, "etag": f'"/part{n}"'} for n in (1, 2, 3)
                    ]
                },
            }
            return httpx.Response(200, json={"token": "done"})
        body = request.read()
        assert b"direct_upload=done" in body and b"prediction_file" not in body
        return httpx.Response(201, json={"id": "upload-uuid", "status": "submitted"})

    client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(cli.httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(
        cli,
        "_submission_metadata",
        lambda user, prefill: {"method_name": "Demo", "method_type": "baseline"},
    )
    progress = []
    real_progress = cli.upload_progress

    @contextmanager
    def recorded_progress(total):
        with real_progress(total) as advance:

            def record(count):
                progress.append(count)
                advance(count)

            yield record

    monkeypatch.setattr(cli, "upload_progress", recorded_progress)
    result = runner.invoke(
        cli.submit_app,
        ["--platform-url", "https://example.org"],
        input=f"user@example.org\nsecret\n1\n{prediction}\n\ny\n",
    )
    assert result.exit_code == 0, result.output
    assert stored == {"/part1": b"0123", "/part2": b"4567", "/part3": b"89"}
    assert "upload-uuid" in result.output
    # Each stored part advances the bar once; the rejected first try of part 2 does not.
    assert progress == [4, 4, 2]
    assert "Uploading" in result.output


def test_upload_progress_counts_every_uploaded_byte(tmp_path, monkeypatch):
    first, second = tmp_path / "predictions.nc", tmp_path / "training.yaml"
    first.write_bytes(b"x" * 200_000)
    second.write_bytes(b"gpu_count: 2\n")
    updates = []

    class Bar:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def update(self, count):  # the signature of older click versions
            updates.append(count)

    monkeypatch.setattr(cli.typer, "progressbar", lambda **kwargs: Bar())
    total = first.stat().st_size + second.stat().st_size
    with cli.upload_progress(total) as advance, first.open("rb") as a, second.open("rb") as b:
        request = httpx.Request(
            "POST",
            "https://example.org/",
            files={
                "prediction_file": (first.name, cli._ProgressReader(a, advance)),
                "runtime_metadata_file": (second.name, cli._ProgressReader(b, advance)),
            },
        )
        request.read()
    assert sum(updates) == total
    assert len(updates) > 2  # streamed in chunks, not one read per file


def test_upload_sizes_are_human_readable():
    assert cli._size(512) == "512 B"
    assert cli._size(1536) == "1.5 KB"
    assert cli._size(5 * 1024**3) == "5.0 GB"


def test_zarr_directory_packaging_preserves_source(tmp_path):
    source = tmp_path / "prediction.zarr"
    source.mkdir()
    (source / "zarr.json").write_text('{"zarr_format":3}')
    with cli.prediction_upload(source) as archive:
        with zipfile.ZipFile(archive) as contents:
            assert contents.read("prediction.zarr/zarr.json") == b'{"zarr_format":3}'
    assert (source / "zarr.json").exists()
    assert not archive.exists()


def test_zarr_symlink_rejected(tmp_path):
    source = tmp_path / "prediction.zarr"
    source.mkdir()
    (source / "link").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="symbolic links"):
        with cli.prediction_upload(source):
            pass


def test_metadata_export_and_no_overwrite(tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    (source / "wandb-metadata.json").write_text(
        json.dumps({"gpu_count": 2, "gpu": "A100"})
    )
    output = tmp_path / "training.yaml"
    result = runner.invoke(
        cli.metadata_app, ["--source", str(source), "--output", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(output.read_text())["gpu_count"] == 2
    before = output.read_bytes()
    result = runner.invoke(
        cli.metadata_app, ["--source", str(source), "--output", str(output)]
    )
    assert result.exit_code == 1 and output.read_bytes() == before


def test_ambiguous_metadata_requires_source_kind(tmp_path):
    (tmp_path / "wandb-metadata.json").write_text("{}")
    (tmp_path / "meta.yaml").write_text("{}")
    result = runner.invoke(
        cli.metadata_app,
        ["--source", str(tmp_path), "--output", str(tmp_path / "out.yaml")],
    )
    assert result.exit_code == 1
    assert "Ambiguous" in result.output


def test_multiple_tracker_runs_require_one_directory(tmp_path):
    for name in ("run1", "run2"):
        run = tmp_path / name
        run.mkdir()
        (run / "wandb-metadata.json").write_text("{}")
    result = runner.invoke(
        cli.metadata_app,
        ["--source", str(tmp_path), "--output", str(tmp_path / "out.yaml")],
    )
    assert result.exit_code == 1
    assert "Multiple W&B runs" in result.output


def test_submission_metadata_leaves_prediction_type_to_platform(monkeypatch):
    prompts = []

    def prompt(text, default="", **kwargs):
        del kwargs
        prompts.append(text)
        return {"Method name": "Ensemble model"}.get(text, default)

    def confirm(text, default=False):
        prompts.append(text)
        return default

    monkeypatch.setattr(client.typer, "prompt", prompt)
    monkeypatch.setattr(client.typer, "confirm", confirm)

    metadata = client._submission_metadata({"first_name": "Ada", "email": "ada@example.org"})

    assert metadata["method_name"] == "Ensemble model"
    assert metadata["authors"] == "Ada"
    assert "deterministic_run" not in metadata
    assert not any("deterministic" in text.lower() and "run" in text.lower() for text in prompts)


def test_submission_metadata_prefill_skips_prompts(monkeypatch):
    prompts = []

    def prompt(text, default="", **kwargs):
        del kwargs
        prompts.append(text)
        return default

    def confirm(text, default=False):
        prompts.append(text)
        return default

    monkeypatch.setattr(client.typer, "prompt", prompt)
    monkeypatch.setattr(client.typer, "confirm", confirm)

    metadata = client._submission_metadata(
        {},
        {
            "method_name": "UNet",
            "organization": "Example Lab",
            "developer_organization": "Model Developers",
            "parameter_count": 12,
        },
    )

    assert metadata["method_name"] == "UNet"
    assert metadata["organization"] == "Example Lab"
    assert metadata["developer_organization"] == "Model Developers"
    assert metadata["parameter_count"] == "12"
    assert not any(
        text.startswith(
            (
                "Method name",
                "Submitting organization",
                "Developer organization",
                "Parameter count",
                "Change submitter details",
            )
        )
        for text in prompts
    )
    assert "Notes, including any pre-processing of the inputs and post-processing of the output [OPTIONAL]" in prompts


def test_prefill_file_validation(tmp_path):
    good = tmp_path / "prefill.yaml"
    # Fields the platform dropped (here pretrained, license, leakage) are ignored with a warning.
    good.write_text(
        "method_name: UNet\npretrained: false\nlicense: MIT\nleakage_statement: none\nruntime_metadata: ~/t.yaml\n"
    )
    assert cli.load_prefill(good) == {
        "method_name": "UNet",
        "runtime_metadata": "~/t.yaml",
    }
    assert cli.load_prefill(None) == {}
    bad = tmp_path / "bad.yaml"
    bad.write_text("method_nam: UNet\n")
    with pytest.raises(cli.typer.BadParameter, match="method_nam"):
        cli.load_prefill(bad)


def test_prefilled_runtime_metadata_is_uploaded(tmp_path, monkeypatch):
    prediction, runtime = tmp_path / "predictions.nc", tmp_path / "training.yaml"
    prediction.write_bytes(b"model output")
    runtime.write_text("gpu_count: 2\n")
    prefill = tmp_path / "prefill.yaml"
    prefill.write_text(f"runtime_metadata: {runtime}\n")

    def handle(request):
        if request.url.path.endswith("/auth/login/"):
            return httpx.Response(200, json={"access": "private-token", "user": {}})
        if request.method == "GET":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "task-uuid",
                        "task_id": "demo",
                        "version": "1",
                        "name": "Demo",
                        "task_family": "infilling",
                    }
                ],
            )
        if request.url.path.endswith("/uploads/start/"):
            return httpx.Response(409, json={"code": "direct_upload_unavailable"})
        body = request.read()
        assert b'name="runtime_metadata_file"' in body and b"gpu_count: 2" in body
        return httpx.Response(201, json={"id": "upload-uuid", "status": "submitted"})

    client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(cli.httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(
        cli, "_submission_metadata", lambda user, prefill: {"method_name": "Demo"}
    )
    result = runner.invoke(
        cli.submit_app,
        ["--platform-url", "https://example.org", "--prefill", str(prefill)],
        input=f"user@example.org\nsecret\n1\n{prediction}\ny\n",
    )
    assert result.exit_code == 0, result.output
    assert f"Path to training/runtime YAML: {runtime}" in result.output
    assert "[OPTIONAL]" not in result.output


H100_STAGE = {"label": "pretraining", "accelerator": "H100-SXM", "num_accelerators": 16, "wall_clock_hours": 48, "precision": "BF16"}


def test_compute_block_is_optional_and_sent_as_json(monkeypatch):
    monkeypatch.setattr(client.typer, "prompt", lambda text, default="", **kwargs: default)
    monkeypatch.setattr(client.typer, "confirm", lambda text, default=False: default)
    base = {"method_name": "UNet"}

    # Without a compute block, submissions stay as before.
    assert "compute" not in client._submission_metadata({}, base)

    metadata = client._submission_metadata({}, {**base, "compute": {"training": [H100_STAGE], "inference": []}})
    assert json.loads(metadata["compute"]) == {
        "training": [
            {"accelerator": "h100-sxm", "num_accelerators": 16, "wall_clock_hours": 48.0, "precision": "bf16", "label": "pretraining"}
        ]
    }


def test_compute_stages_can_be_entered_interactively(monkeypatch):
    answers = iter(["a100-sxm-80gb", 8, 24.0, "bf16"])
    confirms = iter([True, True, False, False])  # Add compute? one training stage, no more, no inference.
    monkeypatch.setattr(client.typer, "prompt", lambda text, default="", **kwargs: next(answers))
    monkeypatch.setattr(client, "_optional_prompt", lambda label, default="": "")
    monkeypatch.setattr(client.typer, "confirm", lambda text, default=False: next(confirms))

    assert client._prompt_compute() == {
        "training": [{"accelerator": "a100-sxm-80gb", "num_accelerators": 8, "wall_clock_hours": 24.0, "precision": "bf16"}]
    }


@pytest.mark.parametrize(
    ("stage", "message"),
    [
        ({**H100_STAGE, "wall_clock_hours": None}, "missing wall_clock_hours"),
        ({**H100_STAGE, "num_accelerators": 0}, "num_accelerators must be >= 1"),
        ({**H100_STAGE, "precision": "int8"}, "precision one of"),
        ({**H100_STAGE, "gpus": 4}, "unknown gpus"),
    ],
)
def test_invalid_compute_stages_are_rejected(stage, message):
    with pytest.raises(client.typer.BadParameter, match=message):
        client.validate_compute({"training": [stage]})


def test_other_accelerator_is_accepted_with_a_warning(capsys):
    block = client.validate_compute({"inference": [{**H100_STAGE, "accelerator": "other", "accelerator_other": "Custom"}]})

    assert block["inference"][0]["accelerator_other"] == "Custom"
    assert "will not be computed" in capsys.readouterr().out


def test_compute_prompt_follows_the_model_questions(monkeypatch):
    prompts = []

    def prompt(text, default="", **kwargs):
        prompts.append(text)
        return {"Method name": "UNet"}.get(text, default)

    def confirm(text, default=False):
        prompts.append(text)
        return default

    monkeypatch.setattr(client.typer, "prompt", prompt)
    monkeypatch.setattr(client.typer, "confirm", confirm)
    client._submission_metadata({})

    position = {text.split(" [")[0].split("?")[0]: index for index, text in enumerate(prompts)}
    assert (
        position["Parameter count (Million)"]
        < position["Add compute resources (for the A100-equivalent cost metrics)"]
        < position["Notes, including any pre-processing of the inputs and post-processing of the output"]
    )



def test_submitter_comes_from_the_account(monkeypatch):
    prompts = []

    def prompt(text, default="", **kwargs):
        prompts.append(text)
        return {"Method name": "UNet"}.get(text, default)

    def confirm(text, default=False):
        prompts.append(text)
        return default  # Keep the account's submitter details.

    monkeypatch.setattr(client.typer, "prompt", prompt)
    monkeypatch.setattr(client.typer, "confirm", confirm)
    user = {"first_name": "Ada", "last_name": "Lovelace", "organization": "Lab", "email": "ada@example.org"}

    metadata = client._submission_metadata(user)

    assert (metadata["authors"], metadata["organization"]) == ("Ada Lovelace", "Lab")
    assert "contact" not in metadata
    assert not {"leakage_confirmed", "leakage_statement"} & set(metadata)
    assert metadata["method_type"] == ""
    assert not any(text.startswith(("Authors", "Team", "Contact", "License", "Is the model")) for text in prompts)



@pytest.mark.parametrize(("value", "valid"), [("1.5", True), ("0", True), ("-1", False), ("nan", False), ("inf", False)])
def test_parameter_count_accepts_fractional_millions(monkeypatch, value, valid):
    monkeypatch.setattr(client.typer, "prompt", lambda text, default="", **kwargs: default)
    monkeypatch.setattr(client.typer, "confirm", lambda text, default=False: default)
    prefill = {"method_name": "UNet", "parameter_count": value}
    if valid:
        assert client._submission_metadata({}, prefill)["parameter_count"] == value
    else:
        with pytest.raises(client.typer.BadParameter, match="non-negative number"):
            client._submission_metadata({}, prefill)


def test_method_type_is_free_text(monkeypatch, capsys):
    prompts = []

    def prompt(text, default="", **kwargs):
        prompts.append(text)
        return {"Method name": "Remapping"}.get(text, "Interpolation baseline" if text.startswith("Method type") else default)

    monkeypatch.setattr(client.typer, "prompt", prompt)
    monkeypatch.setattr(client.typer, "confirm", lambda text, default=False: default)

    metadata = client._submission_metadata({"first_name": "Ada", "last_name": "Lovelace"})

    assert metadata["method_type"] == "Interpolation baseline"
    assert any(text.startswith("Method type (e.g. ML model") for text in prompts)
    # Asked in the platform form's order: name, then type.
    assert prompts.index("Method name") < next(i for i, text in enumerate(prompts) if text.startswith("Method type"))
    assert "Warning" not in capsys.readouterr().out
