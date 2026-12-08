from __future__ import annotations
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
    "team",
    "organization",
    "contact",
    "developer_organization",
    "repository",
    "commit",
    "license",
    "container_image",
    "entrypoint",
    "publication_doi",
    "architecture",
    "parameter_count",
    "pretrained",
    "leakage_statement",
    "run_command",
    "notes",
)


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
    metadata = {
        "method_name": required("method_name", "Method name"),
        "method_type": required(
            "method_type", "Method type", default="deterministic_baseline"
        ),
        "method_description": optional("method_description", "Method description"),
        "authors": optional("authors", "Authors (comma-separated)", full_name),
        "team": optional("team", "Team"),
        "organization": optional(
            "organization",
            "Submitting organization",
            str(user.get("organization") or ""),
        ),
        "contact": optional("contact", "Contact email", str(user.get("email") or "")),
        # The organization that developed the method, which may differ from the submitter's.
        "developer_organization": optional(
            "developer_organization", "Developer organization (if different)"
        ),
        "repository": optional("repository", "Code repository"),
        "commit": optional("commit", "Commit"),
        "license": optional("license", "License", "MIT"),
        "container_image": optional("container_image", "Container image"),
        "entrypoint": optional("entrypoint", "Entrypoint"),
        "publication_doi": optional("publication_doi", "Publication DOI"),
        "architecture": optional("architecture", "Architecture name"),
    }
    parameter_count = optional("parameter_count", "Parameter count (Million)")
    if parameter_count:
        try:
            if int(parameter_count) < 0:
                raise ValueError
        except ValueError as exc:
            raise typer.BadParameter(
                "Parameter count must be a non-negative integer."
            ) from exc
    metadata.update(
        {
            "parameter_count": parameter_count,
            "pretrained": "on"
            if ask(
                "pretrained",
                "Is the model pretrained?",
                lambda: typer.confirm(
                    "Is the model pretrained? [OPTIONAL]", default=False
                ),
            )
            else "",
            "leakage_statement": required(
                "leakage_statement",
                "Leakage statement",
                default="No test-period target data or forbidden data were used.",
            ),
            "run_command": optional("run_command", "Run command"),
            "notes": optional("notes", "Notes"),
        }
    )
    if (
        not metadata["method_name"]
        or not metadata["method_type"]
        or not metadata["leakage_statement"]
    ):
        raise typer.BadParameter(
            "Method name, method type, and leakage statement are required."
        )
    return metadata
