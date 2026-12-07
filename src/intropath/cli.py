"""Command-line entry point: `uv run intropath --help`."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from intropath.config import Settings
from intropath.enrich.profile_extract import extract_profile
from intropath.explain import describe_path, explain_path, path_rationale
from intropath.ingest.linkedin import ExportFormatError
from intropath.llm.client import LLMClient, LLMError
from intropath.log import setup_logging
from intropath.service import Network


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="intropath")
    sub = parser.add_subparsers(dest="command", required=True)

    paths = sub.add_parser("paths", help="rank introduction paths to a company or a person")
    paths.add_argument("--export", type=Path, required=True, help="unpacked LinkedIn export dir")
    paths.add_argument("--profiles", type=Path, help="enriched profiles JSON")
    target = paths.add_mutually_exclusive_group(required=True)
    target.add_argument("--company")
    target.add_argument("--person", help="person id (LinkedIn profile slug)")
    paths.add_argument("--as-of", type=date.fromisoformat, help="reference date YYYY-MM-DD")
    paths.add_argument("-k", type=int, default=5)
    paths.add_argument("--explain", action="store_true", help="add an LLM rationale per path")

    extract = sub.add_parser("extract", help="profile text file -> enriched profile JSON")
    extract.add_argument("file", type=Path)
    extract.add_argument("--id", required=True, help="person id to assign")

    args = parser.parse_args(argv)
    settings = Settings()
    setup_logging(settings.log_level)

    try:
        run(args, settings)
    except ValidationError:
        parser.exit(2, "Проверьте JSON профилей, обязательные поля и формат дат.\n")
    except UnicodeDecodeError:
        parser.exit(2, "Сохраните входные файлы в кодировке UTF-8.\n")
    except OSError:
        parser.exit(2, "Не удалось прочитать файл. Проверьте путь и права доступа.\n")
    except (ExportFormatError, LLMError) as err:
        parser.exit(2, f"{err}\n")


def run(args: argparse.Namespace, settings: Settings) -> None:
    if args.command == "extract":
        person = extract_profile(LLMClient(settings), args.file.read_text("utf-8"), args.id)
        print(json.dumps(person.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return

    if args.k < 1:
        raise ExportFormatError("Число путей должно быть положительным.")
    if not (args.person or args.company or "").strip():
        raise ExportFormatError("Укажите непустое имя цели или компанию.")
    net = Network.from_export(args.export, args.profiles, args.as_of)
    if args.company:
        found = net.paths_to_company(args.company, k=args.k)
    else:
        found = net.paths_to_person(args.person, k=args.k)
    labels = net.labels(company=args.company)
    llm = LLMClient(settings) if args.explain else None
    if not found:
        print("No paths found.")
    for rank, path in enumerate(found, 1):
        print(f"#{rank}\n{describe_path(path, labels)}")
        print(path_rationale(path, labels))
        if llm:
            explanation = explain_path(llm, path, labels)
            print(f"Why: {explanation.summary}\nDraft: {explanation.intro_request}")
        print()
