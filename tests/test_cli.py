import pytest

from intropath.cli import main


def test_cli_reads_message_only_contact(tmp_path, capsys):
    (tmp_path / "Connections.csv").write_text(
        "First Name,Last Name,URL\nDemo,One,https://www.linkedin.com/in/one\n"
    )
    (tmp_path / "messages.csv").write_text(
        "CONVERSATION ID,SENDER PROFILE URL,RECIPIENT PROFILE URLS,DATE\n"
        "a,https://www.linkedin.com/in/owner,https://www.linkedin.com/in/one,2026-01-01\n"
        "b,https://www.linkedin.com/in/owner,https://www.linkedin.com/in/two,2026-01-01\n"
    )
    main(["paths", "--export", str(tmp_path), "--person", "two", "--as-of", "2026-12-07"])
    output = capsys.readouterr().out
    assert "You -> two" in output and "1 LinkedIn messages" in output


def test_cli_invalid_export_has_error_without_row_data(tmp_path, capsys):
    (tmp_path / "Connections.csv").write_text("First Name,Last Name\nPrivate,Example\n")
    with pytest.raises(SystemExit) as exc:
        main(["paths", "--export", str(tmp_path), "--person", "demo"])
    error = capsys.readouterr().err
    assert exc.value.code == 2 and "URL" in error
    assert "Private" not in error and "Traceback" not in error


def test_cli_company_role_and_current_only(capsys):
    main(
        [
            "paths",
            "--export",
            "data/sample",
            "--profiles",
            "data/sample/profiles.json",
            "--company",
            "Acme",
            "--current-only",
            "--role",
            "ML",
        ]
    )
    output = capsys.readouterr().out
    assert "Ivan Petrov" in output
    assert "Anna Smirnova -> Acme" not in output


def test_cli_extract_rejects_reserved_id(tmp_path):
    profile = tmp_path / "p.txt"
    profile.write_text("Jane Doe at Acme")
    with pytest.raises(SystemExit) as exc:
        main(["extract", str(profile), "--id", "target:company"])
    assert exc.value.code == 2
