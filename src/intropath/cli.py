"""Command-line entry point: `uv run intropath --help`."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from intropath.config import Settings
from intropath.enrich.profile_extract import extract_profile, read_profile_bytes
from intropath.explain import describe_path, explain_path, path_rationale, verify_explanation
from intropath.ingest import linkedin
from intropath.ingest.linkedin import ExportFormatError, is_valid_person_id
from intropath.llm.client import LLMClient, LLMError
from intropath.log import setup_logging
from intropath.models import ME
from intropath.query import parse_query
from intropath.resolve.orgs import resolve_orgs_with_llm
from intropath.service import Network, collect_unique_orgs, merge_people, parse_profiles


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="intropath")
    sub = parser.add_subparsers(dest="command", required=True)

    paths = sub.add_parser("paths", help="rank introduction paths to a company or a person")
    paths.add_argument("--export", type=Path, required=True, help="unpacked LinkedIn export dir")
    paths.add_argument("--profiles", type=Path, help="enriched profiles JSON")
    target = paths.add_mutually_exclusive_group(required=True)
    target.add_argument("--company")
    target.add_argument("--person", help="person id (LinkedIn profile slug)")
    target.add_argument("--query", help="free-form search request (requires LLM)")
    paths.add_argument("--as-of", type=date.fromisoformat, help="reference date YYYY-MM-DD")
    paths.add_argument("-k", type=int, default=5)
    paths.add_argument("--current-only", action="store_true", help="exclude former employees")
    paths.add_argument("--role", help="filter company employees by role/headline keywords")
    paths.add_argument("--resolve-orgs", action="store_true", help="merge org aliases via LLM")
    paths.add_argument("--explain", action="store_true", help="add an LLM rationale per path")

    extract = sub.add_parser("extract", help="profile text or PDF file -> enriched profile JSON")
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
    except (LLMError, ValueError) as err:
        parser.exit(2, f"{err}\n")


def run(args: argparse.Namespace, settings: Settings) -> None:
    if args.command == "extract":
        if not is_valid_person_id(args.id):
            raise ExportFormatError(
                "Некорректный ID контакта (нельзя использовать 'me', 'target:company' или пробелы)."
            )
        profile_text = read_profile_bytes(args.file.name, args.file.read_bytes())
        person = extract_profile(LLMClient(settings), profile_text, args.id.strip())
        print(json.dumps(person.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return

    if args.k < 1:
        raise ExportFormatError("Число путей должно быть положительным.")
    raw_target = args.person or args.company or args.query or ""
    if not raw_target.strip():
        raise ExportFormatError("Укажите непустое имя цели, компанию или запрос.")

    need_llm = args.explain or args.resolve_orgs or bool(args.query)
    llm = LLMClient(settings) if need_llm else None

    as_of = args.as_of or date.today()
    people, edges = linkedin.read_export(args.export, as_of)
    profiles = parse_profiles(args.profiles.read_text("utf-8-sig")) if args.profiles else []
    merged_people = merge_people(people, profiles)
    aliases = None
    if args.resolve_orgs and llm is not None:
        aliases = resolve_orgs_with_llm(llm, collect_unique_orgs(merged_people)) or None
    net = Network.build(merged_people, edges, as_of=as_of, org_aliases=aliases)

    company = args.company
    person_id = args.person
    role_filter = args.role
    include_former = not args.current_only

    if args.query and llm is not None:
        known_people = [(p.id, p.name) for p in net.people() if p.id != ME]
        parsed = parse_query(llm, args.query, net.companies(), known_people)
        print(
            f"Query -> kind={parsed.kind}, target={parsed.target}, "
            f"role={parsed.role_filter}, include_former={parsed.include_former}"
        )
        if parsed.kind == "company" and parsed.target:
            company = parsed.target
            role_filter = role_filter or parsed.role_filter
            include_former = include_former and parsed.include_former
        elif parsed.kind == "person" and parsed.target:
            person_id = parsed.target
        else:
            print("No paths found.")
            return

    if company:
        found = net.paths_to_company(
            company,
            k=args.k,
            include_former=include_former,
            role_filter=role_filter,
        )
    else:
        found = net.paths_to_person(person_id, k=args.k)

    labels = net.labels(company=company)
    if not found:
        print("No paths found.")
    for rank, path in enumerate(found, 1):
        print(f"#{rank}\n{describe_path(path, labels)}")
        print(path_rationale(path, labels))
        if args.explain and llm is not None:
            explanation = explain_path(llm, path, labels)
            report = verify_explanation(explanation, path, labels)
            print(f"Why: {explanation.summary}\nDraft: {explanation.intro_request}")
            if not report.is_grounded:
                print(f"Warning (unverified claims): {', '.join(report.unsupported_claims)}")
        print()
