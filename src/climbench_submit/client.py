from __future__ import annotations

import json
import math

import httpx
import typer


def _api_error(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return f"Platform returned HTTP {response.status_code}."
    if isinstance(payload, dict):
        detail = payload.get("detail")
        if detail:
            return str(detail)
        errors = payload.get("errors")
        if isinstance(errors, dict):
            messages = []
            for field, field_errors in errors.items():
                if isinstance(field_errors, list):
                    for error in field_errors:
                        message = (
                            error.get("message") if isinstance(error, dict) else error
                        )
                        messages.append(f"{field}: {message}")
            if messages:
                return "; ".join(messages)
    return f"Platform returned HTTP {response.status_code}."


def _optional_prompt(label: str, default: str = "") -> str:
    return typer.prompt(
        f"{label} [OPTIONAL]", default=default, show_default=bool(default)
    ).strip()


METADATA_FIELDS = (
    "method_name",
    "method_type",
    "method_description",
    "authors",
    "organization",
    "developer_organization",
    "repository",
    "commit",
    "publication_doi",
    "architecture",
    "parameter_count",
    "compute",
    "notes",
)
# No longer asked (the platform dropped them); still accepted in prefill files and ignored.
REMOVED_FIELDS = (
    "team",
    "contact",
    "license",
    "container_image",
    "entrypoint",
    "pretrained",
    "run_command",
    "leakage_confirmed",
    "leakage_statement",
)
# As the platform's method type dropdown.
METHOD_TYPES = ("ml_model", "hybrid", "physical_model", "statistical", "baseline")

# Compute block: training and inference stage lists, from which climbench evaluate derives
# A100-equivalent GPU-hours. Accelerator ids are those of climbench-core's accelerator table.
COMPUTE_PARTS = ("training", "inference")
PRECISIONS = ("fp32", "tf32", "bf16", "fp16", "fp8")
_STAGE_KEYS = ("label", "accelerator", "accelerator_other", "num_accelerators", "wall_clock_hours", "precision")


def _compute_stage(where: str, stage: object) -> dict[str, object]:
    if not isinstance(stage, dict):
        raise typer.BadParameter(f"{where} must be a mapping.")
    unknown = sorted(set(stage) - set(_STAGE_KEYS), key=str)
    missing = [key for key in _STAGE_KEYS[1:] if key != "accelerator_other" and stage.get(key) in (None, "")]
    if unknown or missing:
        problems = [f"unknown {', '.join(map(str, unknown))}" if unknown else "", f"missing {', '.join(missing)}" if missing else ""]
        raise typer.BadParameter(f"{where}: {'; '.join(filter(None, problems))}.")
    try:
        count, hours = int(str(stage["num_accelerators"])), float(stage["wall_clock_hours"])
    except ValueError as exc:
        raise typer.BadParameter(f"{where}: num_accelerators must be an integer and wall_clock_hours a number.") from exc
    precision = str(stage["precision"]).strip().lower()
    if count < 1 or hours <= 0 or precision not in PRECISIONS:
        raise typer.BadParameter(
            f"{where}: num_accelerators must be >= 1, wall_clock_hours > 0, precision one of {', '.join(PRECISIONS)}."
        )
    accelerator = str(stage["accelerator"]).strip().lower()
    if accelerator == "other":
        typer.echo(f"Warning: {where} uses an 'other' accelerator; its compute-cost metric will not be computed.")
    cleaned = {"accelerator": accelerator, "num_accelerators": count, "wall_clock_hours": hours, "precision": precision}
    for key in ("label", "accelerator_other"):
        if str(stage.get(key) or "").strip():
            cleaned[key] = str(stage[key]).strip()
    return cleaned


def validate_compute(value: object) -> dict[str, list[dict[str, object]]]:
    """Check an optional compute block; returns it without empty parts."""
    if value in (None, "", {}):
        return {}
    if not isinstance(value, dict) or set(value) - set(COMPUTE_PARTS):
        raise typer.BadParameter("compute must be a mapping with optional `training` and `inference` stage lists.")
    block = {}
    for part in COMPUTE_PARTS:
        stages = value.get(part) or []
        if not isinstance(stages, list):
            raise typer.BadParameter(f"compute.{part} must be a list of stages.")
        if stages:
            block[part] = [_compute_stage(f"compute.{part} stage {index}", stage) for index, stage in enumerate(stages, 1)]
    return block


def _prompt_compute() -> dict[str, list[dict[str, object]]]:
    if not typer.confirm("Add compute resources (for the A100-equivalent cost metrics)? [OPTIONAL]", default=False):
        return {}
    block: dict[str, list] = {}
    for part, what in (("training", "a training stage"), ("inference", "the inference run")):
        while typer.confirm(f"Add {what}?" if part not in block else f"Add another {part} stage?", default=False):
            accelerator = typer.prompt("Accelerator id (e.g. a100-sxm-80gb, h100-sxm, or other)").strip().lower()
            stage = {
                "label": _optional_prompt("Stage label (e.g. pretraining)"),
                "accelerator": accelerator,
                "accelerator_other": _optional_prompt("Accelerator name") if accelerator == "other" else "",
                "num_accelerators": typer.prompt("Number of accelerators", type=int),
                "wall_clock_hours": typer.prompt("Wall-clock hours", type=float),
                "precision": typer.prompt(f"Precision ({', '.join(PRECISIONS)}; mixed: the 16-bit type)", default="bf16"),
            }
            block.setdefault(part, []).append(stage)
    return validate_compute(block)


def _submission_metadata(
    user: dict[str, object], prefill: dict[str, object] | None = None
) -> dict[str, str]:
    prefill = prefill or {}

    def ask(key: str, label: str, prompt):
        # Prefilled answers are shown instead of prompted, so repeated
        # submissions only ask for what is missing from the prefill file.
        if key not in prefill:
            return prompt()
        value = prefill[key]
        if not isinstance(value, bool):
            value = "" if value is None else str(value).strip()
        typer.echo(f"{label}: {value}")
        return value

    def required(key: str, label: str, default: str | None = None) -> str:
        return ask(key, label, lambda: typer.prompt(label, default=default).strip())

    def optional(key: str, label: str, default: str = "") -> str:
        return ask(key, label, lambda: _optional_prompt(label, default))

    full_name = " ".join(
        value
        for value in (
            str(user.get("first_name") or "").strip(),
            str(user.get("last_name") or "").strip(),
        )
        if value
    )
    method_type = optional("method_type", f"Method type ({', '.join(METHOD_TYPES)})")
    if method_type and method_type not in METHOD_TYPES:
        typer.echo(f"Warning: method type {method_type!r} is not one of {', '.join(METHOD_TYPES)}.")
    metadata = {
        "method_name": required("method_name", "Method name"),
        "method_type": method_type,
        "method_description": optional("method_description", "Method description"),
    }
    # The submitter comes from the account, as on the platform form; the contact
    # email is always the account's.
    authors = prefill.get("authors", full_name)
    organization = prefill.get("organization", user.get("organization") or "")
    typer.echo(f"Submitting as {authors or '(no authors)'}{f' · {organization}' if organization else ''}")
    if "authors" not in prefill and "organization" not in prefill and typer.confirm(
        "Change submitter details? [OPTIONAL]", default=False
    ):
        authors = _optional_prompt("Authors (comma-separated)", str(authors or ""))
        organization = _optional_prompt("Submitting organization", str(organization or ""))
    metadata.update(
        {
            "authors": str(authors or "").strip(),
            "organization": str(organization or "").strip(),
            # The organization that developed the method, which may differ from the submitter's.
            "developer_organization": optional(
                "developer_organization", "Developer organization (if different)"
            ),
            "repository": optional("repository", "Code repository"),
            "commit": optional("commit", "Commit"),
            "publication_doi": optional("publication_doi", "Publication DOI"),
            "architecture": optional("architecture", "Architecture name"),
        }
    )
    parameter_count = optional("parameter_count", "Parameter count (Million)")
    if parameter_count:
        try:
            if not 0 <= float(parameter_count) < math.inf:
                raise ValueError
        except ValueError as exc:
            raise typer.BadParameter(
                "Parameter count must be a non-negative number of millions, for example 1.5."
            ) from exc
    metadata["parameter_count"] = parameter_count
    # Compute resources follow the model questions, as on the platform form.
    if "compute" in prefill:
        compute = validate_compute(prefill["compute"])
        typer.echo(f"Compute resources: {json.dumps(compute) if compute else ''}")
    else:
        compute = _prompt_compute()
    if compute:
        metadata["compute"] = json.dumps(compute)
    metadata["notes"] = optional("notes", "Notes, including any pre-processing of the inputs and post-processing of the output")
    if not metadata["method_name"]:
        raise typer.BadParameter("Method name is required.")
    return metadata
