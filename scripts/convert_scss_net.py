import json
from dataclasses import asdict
from pathlib import Path

from solarsight.data.scss_net_ingest import (
    IngestionIssue,
    get_scss_net_dataset_spec,
    iter_scss_net_annotations,
)

for archive_type in ("ar", "ch"):

    archive_path = Path(f"data/sources/scss-net/data/{archive_type}_custom.zip")
    output_root = Path("data/annotations")

    dataset = get_scss_net_dataset_spec(archive_path)
    output_directory = output_root / dataset.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)

    issues: list[IngestionIssue] = []
    converted_count = 0

    for annotation in iter_scss_net_annotations(
        archive_path,
        on_invalid="skip",
        issues=issues,
    ):
        filename = Path(annotation.source.original_file).stem + ".json"
        output_path = output_directory / filename

        output_path.write_text(
            annotation.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

        converted_count += 1

    # Save a report of rejected source annotations.
    if issues:
        report_directory = output_root / "reports"
        report_directory.mkdir(parents=True, exist_ok=True)

        report_path = report_directory / f"{archive_path.stem}_invalid.json"

        report_path.write_text(
            json.dumps(
                [asdict(issue) for issue in issues],
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    print(f"Converted: {converted_count}")
    print(f"Rejected:  {len(issues)}")

    if issues:
        print(f"Rejection report: {report_path}")