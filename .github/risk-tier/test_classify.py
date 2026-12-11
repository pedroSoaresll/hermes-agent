"""Tests for .github/risk-tier/classify.py, the Hermes fork's merge risk-tier classifier.

Written as unittest cases, the style of the barx-workspace canonical tests, so they run under
unittest and under pytest. Run from the repo root:

    python -m pytest .github/risk-tier/test_classify.py -q -p no:cacheprovider
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CLASSIFIER = HERE / "classify.py"
REAL_CONFIG = ROOT / ".github" / "risk-tiers.yml"

_spec = importlib.util.spec_from_file_location("risk_tier_classify", CLASSIFIER)
assert _spec is not None and _spec.loader is not None
classify = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = classify
_spec.loader.exec_module(classify)

REAL_CONFIG_TEXT = REAL_CONFIG.read_text(encoding="utf-8")
# Built at runtime so that this file holds no literal key material or token shape.
PEM_HEADER = "-----BEGIN " + "OPENSSH PRIVATE KEY" + "-----"
AWS_KEY_ID = "AKIA" + "Q" * 16
EXEMPT_BODY = "size:exempt: generated fixture table"
GATE_FIELDS = {
    "tier",
    "label",
    "classes",
    "reasons",
    "size_lines",
    "size_budget",
    "merge_permitted",
}

INLINE_CONFIG = """\
version: 1
size_budget: 10
generated:
  - "**/*.snap"
allow_paths:
  - "db/**"
classes:
  secrets:
    paths:
      - ".env"
  migrations:
    merge_permitted: true
    paths:
      - "db/**"
"""


def _fc(
    path: str,
    added: int = 1,
    deleted: int = 0,
    *,
    symlink: bool = False,
    submodule: bool = False,
):
    return classify.FileChange(path, added, deleted, symlink, submodule)


def _hits(patch: str) -> dict[str, set[str]]:
    return classify.scan_patch(patch)[0]


def _verdict(files, *, content=None, labels=(), body="", config_text=REAL_CONFIG_TEXT):
    config = classify.parse_config(config_text)
    return classify.classify(config, files, content or {}, list(labels), body)


class ParseConfigTests(unittest.TestCase):
    def test_repo_config_has_two_l4_classes_and_review_classes_that_hold(self) -> None:
        config = classify.parse_config(REAL_CONFIG_TEXT)
        self.assertEqual(config.size_budget, 800)
        self.assertEqual(config.size_budget_bytes, 131072)
        self.assertEqual(list(config.classes), ["governance", "secrets"])
        for spec in config.classes.values():
            self.assertFalse(spec.merge_permitted, spec.name)
        self.assertEqual(
            {name: spec.holds_merge for name, spec in config.review.items()},
            {
                "workflows": True,
                "dependency-locks": True,
                "credential-code": False,
                "token-strings": True,
            },
        )

    def test_unknown_top_level_key_is_refused(self) -> None:
        text = 'version: 1\nbogus: 2\nclasses:\n  a:\n    paths:\n      - ".env"\n'
        with self.assertRaisesRegex(classify.ClassifierError, "unknown keys"):
            classify.parse_config(text)

    def test_unrecognised_line_is_refused_not_skipped(self) -> None:
        text = 'version: 1\nclasses:\n  a:\n    paths:\n      - ".env"\n    this is not yaml\n'
        with self.assertRaisesRegex(classify.ClassifierError, "not understood"):
            classify.parse_config(text)

    def test_class_without_paths_or_content_is_refused(self) -> None:
        text = "version: 1\nclasses:\n  a:\n    description: nothing to match\n"
        with self.assertRaisesRegex(classify.ClassifierError, "needs paths or content"):
            classify.parse_config(text)

    def test_unknown_content_rule_is_refused(self) -> None:
        text = 'version: 1\nclasses:\n  a:\n    content:\n      - no-such-rule\n    paths:\n      - "x"\n'
        with self.assertRaisesRegex(classify.ClassifierError, "unknown content rule"):
            classify.parse_config(text)

    def test_review_class_cannot_permit_a_merge(self) -> None:
        text = (
            'version: 1\nclasses:\n  a:\n    paths:\n      - "x"\n'
            'review:\n  b:\n    merge_permitted: true\n    paths:\n      - "y"\n'
        )
        with self.assertRaisesRegex(classify.ClassifierError, "cannot permit a merge"):
            classify.parse_config(text)

    def test_tab_indentation_is_refused(self) -> None:
        with self.assertRaisesRegex(classify.ClassifierError, "tabs"):
            classify.parse_config("version: 1\nclasses:\n\ta:\n")

    def test_version_must_be_the_integer_one(self) -> None:
        for bad in ("version: 2", "version: true", "version: x"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(
                    classify.ClassifierError, "version must be 1"
                ):
                    classify.parse_config(
                        f'{bad}\nclasses:\n  a:\n    paths:\n      - "x"\n'
                    )

    def test_size_budget_must_be_a_positive_integer(self) -> None:
        for bad in ("size_budget: 0", "size_budget: -5", "size_budget: many"):
            with self.subTest(bad=bad):
                text = f'version: 1\n{bad}\nclasses:\n  a:\n    paths:\n      - "x"\n'
                with self.assertRaisesRegex(classify.ClassifierError, "size_budget"):
                    classify.parse_config(text)

    def test_config_needs_at_least_one_l4_class(self) -> None:
        text = 'version: 1\nreview:\n  a:\n    paths:\n      - "x"\n'
        with self.assertRaisesRegex(classify.ClassifierError, "at least one L4 class"):
            classify.parse_config(text)

    def test_a_name_cannot_be_both_class_and_review(self) -> None:
        text = (
            'version: 1\nclasses:\n  a:\n    paths:\n      - "x"\n'
            'review:\n  a:\n    paths:\n      - "y"\n'
        )
        with self.assertRaisesRegex(
            classify.ClassifierError, "both classes and review"
        ):
            classify.parse_config(text)


class GlobTests(unittest.TestCase):
    CASES = [
        ("**/.env", ".env", True),
        ("**/.env", "app/.env", True),
        ("**/.env", "app/x.env", False),
        (".env.*", ".env.local", True),
        (".env.*", "a/.env.local", False),
        ("*.pem", "a/b.pem", False),
        ("**/*.pem", "a/b.pem", True),
        (".github/workflows/**", ".github/workflows/ci.yaml", True),
        (".github/workflows/**", ".github/workflow.yaml", False),
        ("**/uv.lock", "uv.lock", True),
        ("**/uv.lock", "pm/uv.lock", True),
        ("**/uv.lock", "uv.lock.bak", False),
        ("**/*credential*.py", "plugins/x/credentials.py", True),
        ("**/*credential*.py", "plugins/x/credentials.json", False),
        ("*.txt", "a/b.txt", False),
    ]

    def test_glob_matches_expected_paths(self) -> None:
        for glob, path, expected in self.CASES:
            with self.subTest(glob=glob, path=path):
                matched = classify.glob_regex(glob).fullmatch(path) is not None
                self.assertEqual(matched, expected)


class ScanPatchTests(unittest.TestCase):
    NEW_PEM_FILE = (
        "diff --git a/x.pem b/x.pem\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/x.pem\n"
        "@@ -0,0 +1,2 @@\n"
        f"+{PEM_HEADER}\n"
        "+MIIEpAIBAAKCAQEA\n"
    )

    def test_added_pem_header_line_hits_private_key(self) -> None:
        self.assertEqual(_hits(self.NEW_PEM_FILE), {"private-key": {"x.pem"}})

    def test_code_that_mentions_a_pem_header_inside_a_string_does_not_hit(self) -> None:
        patch = (
            "diff --git a/redact.py b/redact.py\n"
            "--- a/redact.py\n"
            "+++ b/redact.py\n"
            "@@ -1 +1 @@\n"
            '+    PATTERN = r"-----BEGIN [A-Z ]*PRIVATE KEY"\n'
        )
        self.assertEqual(_hits(patch), {})

    def test_removed_pem_header_line_hits_and_keeps_the_old_path(self) -> None:
        patch = (
            "diff --git a/old.txt b/old.txt\n"
            "deleted file mode 100644\n"
            "--- a/old.txt\n"
            "+++ /dev/null\n"
            "@@ -1 +0,0 @@\n"
            f"-{PEM_HEADER}\n"
        )
        self.assertEqual(_hits(patch), {"private-key": {"old.txt"}})

    def test_added_line_that_looks_like_a_file_header_does_not_change_the_path(
        self,
    ) -> None:
        patch = (
            "diff --git a/a.txt b/a.txt\n"
            "--- a/a.txt\n"
            "+++ b/a.txt\n"
            "@@ -1 +1,2 @@\n"
            "+++ b/other.txt\n"
            f"+{PEM_HEADER}\n"
        )
        self.assertEqual(_hits(patch), {"private-key": {"a.txt"}})

    def test_token_shape_hits_token_shape_rule(self) -> None:
        patch = (
            "diff --git a/t.py b/t.py\n"
            "--- a/t.py\n"
            "+++ b/t.py\n"
            "@@ -0,0 +1 @@\n"
            f'+KEY = "{AWS_KEY_ID}"\n'
        )
        self.assertEqual(_hits(patch), {"token-shape": {"t.py"}})

    def test_hits_are_attributed_per_file_across_a_multi_file_patch(self) -> None:
        clean = (
            "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -0,0 +1 @@\n+x = 1\n"
        )
        self.assertEqual(_hits(clean + self.NEW_PEM_FILE), {"private-key": {"x.pem"}})


class ClassifyTests(unittest.TestCase):
    def test_env_file_is_l4_and_not_permitted(self) -> None:
        verdict = _verdict([_fc(".env")])
        self.assertEqual(verdict["tier"], "L4")
        self.assertFalse(verdict["merge_permitted"])
        self.assertEqual(verdict["classes"], ["secrets"])
        self.assertIn("secrets: path .env", verdict["reasons"])

    def test_gate_files_are_l4_so_a_pr_cannot_rewrite_its_own_policy(self) -> None:
        for path in (
            ".github/risk-tiers.yml",
            ".github/risk-tier/classify.py",
            ".github/CODEOWNERS",
        ):
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertEqual(verdict["tier"], "L4")
                self.assertEqual(verdict["classes"], ["governance"])
                self.assertFalse(verdict["merge_permitted"])

    def test_env_example_is_l4_by_design(self) -> None:
        self.assertEqual(_verdict([_fc(".env.example", 40, 2)])["tier"], "L4")

    def test_credential_code_module_is_review_not_l4(self) -> None:
        verdict = _verdict(
            [_fc("plugins/config_backends/remote/credentials.py", 20, 3)]
        )
        self.assertEqual(verdict["tier"], "T1")
        # Round 3 changed this expectation: the module does not hold by its own class (review, not L4),
        # but it is off the default-deny allowlist, so the PR is held.
        self.assertIs(verdict["merge_permitted"], False)
        self.assertEqual(verdict["classes"], [])
        self.assertIn(
            "credential-code: path plugins/config_backends/remote/credentials.py",
            verdict["review"],
        )

    def test_plain_source_change_is_t1_and_held_by_default_deny(self) -> None:
        # Round 3 changed this expectation: source is off the allowlist, so it is held (was permitted).
        verdict = _verdict([_fc("agent/loop.py", 3, 1)])
        self.assertEqual(verdict["tier"], "T1")
        self.assertIs(verdict["merge_permitted"], False)
        self.assertEqual(verdict["off_allowlist"], ["agent/loop.py"])
        self.assertEqual(verdict["review"], [])
        self.assertEqual(verdict["size_lines"], 4)
        self.assertEqual(verdict["label"], "risk:T1")

    def test_workflow_and_lock_changes_stay_t1_listed_for_review_and_hold(self) -> None:
        verdict = _verdict(
            [_fc(".github/workflows/ci.yaml", 4, 0), _fc("uv.lock", 6, 6)]
        )
        self.assertEqual(verdict["tier"], "T1")
        self.assertFalse(verdict["merge_permitted"])
        self.assertEqual(verdict["classes"], [])
        self.assertIn("workflows: path .github/workflows/ci.yaml", verdict["review"])
        self.assertIn("dependency-locks: path uv.lock", verdict["review"])

    def test_large_change_is_t2_and_blocked(self) -> None:
        verdict = _verdict([_fc("agent/big.py", 500, 301)])
        self.assertEqual(verdict["tier"], "T2")
        self.assertFalse(verdict["merge_permitted"])
        self.assertEqual(verdict["size_lines"], 801)
        self.assertFalse(verdict["size_exempt"])

    def test_size_exempt_needs_the_label_and_the_body_line(self) -> None:
        # Round 3: the path is under docs/ (allowlisted). agent/big.py with the pair is held; see
        # DefaultDenyTests.test_size_exempt_does_not_lift_a_default_deny_hold.
        files = [_fc("docs/big.md", 900, 0)]
        self.assertFalse(_verdict(files, labels=[])["merge_permitted"])
        self.assertFalse(
            _verdict(files, labels=["size:exempt"], body="")["merge_permitted"]
        )
        self.assertFalse(
            _verdict(files, body=EXEMPT_BODY, labels=[])["merge_permitted"],
            "the body line alone is not an approval",
        )
        verdict = _verdict(files, labels=["size:exempt"], body=EXEMPT_BODY)
        self.assertTrue(verdict["merge_permitted"])
        self.assertTrue(verdict["size_exempt"])
        self.assertEqual(verdict["size_exempt_reason"], "generated fixture table")

    def test_generated_paths_are_not_counted(self) -> None:
        verdict = _verdict(
            [_fc("gen/x.snap", 500, 0), _fc("src/a.py", 3, 0)],
            config_text=INLINE_CONFIG,
        )
        self.assertEqual(verdict["size_lines"], 3)
        self.assertEqual(verdict["tier"], "T1")

    def test_symlink_and_submodule_are_listed_and_hold(self) -> None:
        # Round 3 changed this expectation: symlinks and submodule pointers hold (were review only).
        verdict = _verdict(
            [
                _fc("alias.md", 1, 0, symlink=True),
                _fc("vendor/lib", 1, 1, submodule=True),
            ]
        )
        self.assertEqual(verdict["tier"], "T1")
        self.assertIs(verdict["merge_permitted"], False)
        self.assertIn("symlink: path alias.md", verdict["review"])
        self.assertIn("submodule: path vendor/lib", verdict["review"])

    def test_private_key_content_is_l4_even_outside_secret_paths(self) -> None:
        verdict = _verdict(
            [_fc("notes.txt", 1, 0)], content={"private-key": {"notes.txt"}}
        )
        self.assertEqual(verdict["tier"], "L4")
        self.assertIn("secrets: private-key in notes.txt", verdict["reasons"])

    def test_token_shape_is_review_and_holds_the_merge(self) -> None:
        verdict = _verdict(
            [_fc("tests/t.py", 1, 0)], content={"token-shape": {"tests/t.py"}}
        )
        self.assertEqual(verdict["tier"], "T1")
        self.assertFalse(verdict["merge_permitted"])
        self.assertIn("token-strings: token-shape in tests/t.py", verdict["review"])

    def test_merge_permitted_class_over_budget_needs_the_exempt_pair(self) -> None:
        files = [_fc("db/0001.sql", 900, 0)]
        blocked = _verdict(files, config_text=INLINE_CONFIG)
        self.assertEqual(blocked["tier"], "L4")
        self.assertFalse(blocked["merge_permitted"])
        self.assertEqual(blocked["classes"], ["migrations"])
        permitted = _verdict(
            files, config_text=INLINE_CONFIG, labels=["size:exempt"], body=EXEMPT_BODY
        )
        self.assertEqual(permitted["tier"], "L4")
        self.assertTrue(permitted["merge_permitted"])

    def test_verdict_carries_every_field_the_gate_reads(self) -> None:
        verdict = _verdict([_fc("src/a.py")])
        self.assertTrue(GATE_FIELDS <= set(verdict))
        self.assertIsInstance(verdict["merge_permitted"], bool)

    def test_review_hits_hold_the_merge_but_keep_the_tier(self) -> None:
        cases = (
            ("workflow", [_fc(".github/workflows/ci.yml", 4, 0)], None),
            ("lock file", [_fc("uv.lock", 6, 6)], None),
            ("AWS key in app.py", [_fc("app.py", 1, 0)], {"token-shape": {"app.py"}}),
        )
        for name, files, content in cases:
            with self.subTest(name):
                verdict = _verdict(files, content=content)
                self.assertEqual(verdict["tier"], "T1")
                self.assertIs(verdict["merge_permitted"], False)
                self.assertTrue(
                    any(
                        reason.startswith("merge held") for reason in verdict["reasons"]
                    ),
                    verdict["reasons"],
                )

    def test_secret_like_names_match_in_any_case_and_extension(self) -> None:
        for path in (".ENV", "secrets.env", "credentials.yaml", "Credentials.json"):
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertEqual(verdict["tier"], "L4")
                self.assertIs(verdict["merge_permitted"], False)
                self.assertEqual(verdict["classes"], ["secrets"])

    def test_aws_key_id_is_matched_when_glued_to_other_text(self) -> None:
        patch = (
            "diff --git a/t.py b/t.py\n--- a/t.py\n+++ b/t.py\n@@ -0,0 +1 @@\n"
            f'+KEY = "x{AWS_KEY_ID}y"\n'
        )
        content = _hits(patch)
        self.assertEqual(content, {"token-shape": {"t.py"}})
        verdict = _verdict([_fc("t.py", 1, 0)], content=content)
        self.assertIs(verdict["merge_permitted"], False)


class ScanAndNumstatUnitTests(unittest.TestCase):
    def test_numstat_parses_paths_with_spaces(self) -> None:
        data = b"3\t1\tdocs/my note.md\x00"
        self.assertEqual(classify.parse_numstat(data), {"docs/my note.md": (3, 1)})

    def test_numstat_binary_row_carries_no_counts(self) -> None:
        self.assertEqual(
            classify.parse_numstat(b"-\t-\tbin.dat\x00"), {"bin.dat": (None, None)}
        )

    def test_numstat_garbage_counts_are_refused(self) -> None:
        with self.assertRaisesRegex(
            classify.ClassifierError, "unreadable numstat counts"
        ):
            classify.parse_numstat(b"x\ty\tfile.txt\x00")

    def test_scan_patch_counts_added_and_deleted_lines_per_path(self) -> None:
        patch = (
            "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,3 @@\n"
            "-old one\n-old two\n+new one\n+new two\n+new three\n"
            "diff --git a/b.bin b/b.bin\n--- a/b.bin\n+++ b/b.bin\n@@ -0,0 +1 @@\n+blob\n"
        )
        counts = classify.scan_patch(patch).counts
        self.assertEqual(counts, {"a.py": (3, 2), "b.bin": (1, 0)})

    def test_reconcile_takes_binary_counts_from_the_patch(self) -> None:
        rows = {"img.png": (None, None), "a.py": (2, 1)}
        settled = classify.reconcile_counts(
            rows, {"img.png": (1005, 0), "a.py": (2, 1)}
        )
        self.assertEqual(settled, {"img.png": (1005, 0), "a.py": (2, 1)})

    def test_reconcile_refuses_a_binary_row_with_no_text_diff(self) -> None:
        with self.assertRaisesRegex(classify.ClassifierError, "no text diff"):
            classify.reconcile_counts({"blob.bin": (None, None)}, {})

    def test_reconcile_refuses_text_rows_that_disagree_with_the_patch(self) -> None:
        with self.assertRaisesRegex(classify.ClassifierError, "disagree"):
            classify.reconcile_counts({"a.py": (2, 1)}, {"a.py": (5, 1)})

    def test_reconcile_gives_a_mode_only_change_zero_lines(self) -> None:
        self.assertEqual(
            classify.reconcile_counts({"run.sh": (0, 0)}, {}), {"run.sh": (0, 0)}
        )

    def test_raw_flags_symlink_and_submodule_modes(self) -> None:
        data = b":120000 120000 aa bb M\x00link\x00:000000 160000 00 cc A\x00vendor\x00"
        self.assertEqual(
            classify.parse_raw(data),
            {"link": (True, False), "vendor": (False, True)},
        )

    def test_every_git_call_uses_zero_context_and_unquoted_paths(self) -> None:
        # numstat and the -U0 patch must share one context size, or git can count one file differently.
        seen: list[list[str]] = []

        class _Done:
            returncode = 0
            stdout = b""
            stderr = b""

        def fake_run(cmd, **kwargs):
            seen.append(list(cmd))
            return _Done()

        original = classify.subprocess.run
        classify.subprocess.run = fake_run
        try:
            classify.read_changes(ROOT, "a" * 40, "b" * 40)
        finally:
            classify.subprocess.run = original
        self.assertGreaterEqual(len(seen), 3)
        for cmd in seen:
            self.assertIn("diff.context=0", cmd)
            self.assertIn("core.quotePath=false", cmd)

    def test_range_refuses_option_like_or_empty_refs(self) -> None:
        for base, head in (("--output=/tmp/x", "abc"), ("", "abc"), ("abc def", "ghi")):
            with self.subTest(base=base):
                with self.assertRaisesRegex(
                    classify.ClassifierError, "not a commit reference"
                ):
                    classify.read_changes(ROOT, base, head)


def _git(repo: pathlib.Path, *args: str) -> str:
    cmd = [
        "git",
        "-C",
        str(repo),
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        *args,
    ]
    return subprocess.run(
        cmd, capture_output=True, text=True, check=True
    ).stdout.strip()


class RepoCaseMixin:
    """A real git repository with the real risk-tiers.yml, and a helper that runs the CLI the gate runs."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = pathlib.Path(tmp.name)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        _git(self.repo, "init", "-q", "-b", "main")
        (self.repo / ".github").mkdir()
        shutil.copyfile(REAL_CONFIG, self.repo / ".github" / "risk-tiers.yml")
        (self.repo / "README.md").write_text("base\n", encoding="utf-8")
        self.base = self._commit("base")

    def _commit(self, message: str) -> str:
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "--allow-empty", "-m", message)
        return _git(self.repo, "rev-parse", "HEAD")

    def _run(
        self,
        head: str,
        *,
        base: str | None = None,
        labels=(),
        body: str = "",
        config: pathlib.Path | None = None,
    ):
        body_file = self.tmp / "body.txt"
        body_file.write_text(body, encoding="utf-8")
        # The --flag=value form keeps an option-like ref as a value, so the classifier's own check runs.
        cmd = [
            sys.executable,
            "-I",
            str(CLASSIFIER),
            f"--repo={self.repo}",
            f"--config={config or self.repo / '.github' / 'risk-tiers.yml'}",
            f"--base={base or self.base}",
            f"--head={head}",
            f"--labels-json={json.dumps(list(labels))}",
            f"--body={body_file}",
        ]
        return subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=120
        )


class ClassifierCliTests(RepoCaseMixin, unittest.TestCase):
    """End to end: a real git repository, the real risk-tiers.yml, and the CLI the gate runs."""

    def test_env_file_is_l4_through_the_cli(self) -> None:
        (self.repo / ".env").write_text("API_TOKEN=placeholder\n", encoding="utf-8")
        proc = self._run(self._commit("add env"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdict = json.loads(proc.stdout)
        self.assertEqual(verdict["tier"], "L4")
        self.assertFalse(verdict["merge_permitted"])
        self.assertEqual(verdict["classes"], ["secrets"])

    def test_plain_change_is_t1_with_every_gate_field(self) -> None:
        (self.repo / "src").mkdir()
        (self.repo / "src" / "app.py").write_text(
            "a = 1\nb = 2\nc = 3\n", encoding="utf-8"
        )
        proc = self._run(self._commit("small change"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdict = json.loads(proc.stdout)
        self.assertEqual(verdict["tier"], "T1")
        # Round 3 changed this expectation: src/ is off the default-deny allowlist (was permitted).
        self.assertIs(verdict["merge_permitted"], False)
        self.assertEqual(verdict["off_allowlist"], ["src/app.py"])
        self.assertEqual(verdict["review"], [])
        self.assertTrue(GATE_FIELDS <= set(verdict))

    def test_large_change_is_t2_until_the_exempt_pair_is_present(self) -> None:
        # Round 3: moved under docs/ so the size exemption is tested on an allowlisted path.
        (self.repo / "docs").mkdir()
        (self.repo / "docs" / "big.md").write_text("line\n" * 900, encoding="utf-8")
        head = self._commit("big change")
        blocked = json.loads(self._run(head).stdout)
        self.assertEqual(blocked["tier"], "T2")
        self.assertIs(blocked["merge_permitted"], False)
        exempt = json.loads(
            self._run(head, labels=["size:exempt"], body=EXEMPT_BODY).stdout
        )
        self.assertIs(exempt["merge_permitted"], True)
        self.assertIs(exempt["size_exempt"], True)

    def test_pem_header_line_in_a_text_file_is_l4(self) -> None:
        (self.repo / "notes.txt").write_text(f"{PEM_HEADER}\nAAAA\n", encoding="utf-8")
        verdict = json.loads(self._run(self._commit("paste key")).stdout)
        self.assertEqual(verdict["tier"], "L4")
        self.assertIn("secrets: private-key in notes.txt", verdict["reasons"])

    def test_binary_asset_is_classified_not_refused(self) -> None:
        (self.repo / "icon.png").write_bytes(
            b"\x89PNG\r\n\x1a\n\x00\x00" + b"row\n" * 40
        )
        proc = self._run(self._commit("add icon"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdict = json.loads(proc.stdout)
        self.assertEqual(verdict["tier"], "T1")
        self.assertGreater(verdict["size_lines"], 0)

    def test_binary_secret_file_is_still_l4(self) -> None:
        (self.repo / "deploy.pem").write_bytes(b"\x00\x01binary key\x00" + b"\n" * 3)
        verdict = json.loads(self._run(self._commit("add pem")).stdout)
        self.assertEqual(verdict["tier"], "L4")
        self.assertIn("secrets: path deploy.pem", verdict["reasons"])

    def test_deleting_a_secret_file_is_l4(self) -> None:
        (self.repo / ".env").write_text("A=1\n", encoding="utf-8")
        with_env = self._commit("add env")
        os.remove(self.repo / ".env")
        head = self._commit("remove env")
        verdict = json.loads(self._run(head, base=with_env).stdout)
        self.assertEqual(verdict["tier"], "L4")
        self.assertIn("secrets: path .env", verdict["reasons"])

    def test_workflow_change_is_review_not_l4_and_holds_the_merge(self) -> None:
        (self.repo / ".github" / "workflows").mkdir(parents=True)
        (self.repo / ".github" / "workflows" / "ci.yml").write_text(
            "name: ci\n", encoding="utf-8"
        )
        verdict = json.loads(self._run(self._commit("add workflow")).stdout)
        self.assertEqual(verdict["tier"], "T1")
        self.assertIs(verdict["merge_permitted"], False)
        self.assertIn("workflows: path .github/workflows/ci.yml", verdict["review"])

    def test_symlink_is_review_not_l4(self) -> None:
        os.symlink("README.md", self.repo / "alias.md")
        verdict = json.loads(self._run(self._commit("add link")).stdout)
        self.assertEqual(verdict["tier"], "T1")
        self.assertIn("symlink: path alias.md", verdict["review"])

    def test_token_string_is_review_not_l4(self) -> None:
        (self.repo / "t.py").write_text(f'KEY = "{AWS_KEY_ID}"\n', encoding="utf-8")
        verdict = json.loads(self._run(self._commit("add token-shaped string")).stdout)
        self.assertEqual(verdict["tier"], "T1")
        self.assertIn("token-strings: token-shape in t.py", verdict["review"])

    def test_unknown_base_is_refused_with_exit_two(self) -> None:
        head = self._commit("empty")
        proc = self._run(head, base="0" * 40)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")
        self.assertTrue(proc.stderr.startswith("error:"), proc.stderr)

    def test_option_like_base_is_refused_before_git_runs(self) -> None:
        head = self._commit("empty")
        proc = self._run(head, base="--output=/tmp/should-not-exist")
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")

    def test_empty_diff_is_refused_not_t1(self) -> None:
        proc = self._run(self.base)
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(proc.stdout, "")
        self.assertIn("no changed files", proc.stderr)
        self.assertIn("merge_permitted is false", proc.stderr)
        with self.assertRaisesRegex(classify.ClassifierError, "no changed files"):
            _verdict([])

    def test_one_huge_added_line_is_t2_and_merge_held(self) -> None:
        (self.repo / "blob.txt").write_text(
            "x" * (3 * 1024 * 1024) + "\n", encoding="utf-8"
        )
        proc = self._run(self._commit("one huge line"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdict = json.loads(proc.stdout)
        self.assertEqual(verdict["tier"], "T2")
        self.assertIs(verdict["merge_permitted"], False)
        self.assertTrue(
            any("4096" in reason for reason in verdict["reasons"]), verdict["reasons"]
        )

    def test_byte_heavy_change_is_t2_until_the_exempt_pair(self) -> None:
        # 200 lines of 1000 bytes: under the 800-line budget, over the byte budget.
        # Round 3: moved under docs/ so the size exemption is tested on an allowlisted path.
        (self.repo / "docs").mkdir()
        (self.repo / "docs" / "rows.md").write_text(
            ("y" * 999 + "\n") * 200, encoding="utf-8"
        )
        head = self._commit("wide rows")
        blocked = json.loads(self._run(head).stdout)
        self.assertEqual(blocked["tier"], "T2")
        self.assertIs(blocked["merge_permitted"], False)
        exempt = json.loads(
            self._run(head, labels=["size:exempt"], body=EXEMPT_BODY).stdout
        )
        self.assertIs(exempt["merge_permitted"], True)

    def test_pem_header_inside_a_one_line_json_value_is_l4(self) -> None:
        line = (
            '{"type": "service_account", "private_key": "'
            + PEM_HEADER
            + '\\nMIIEpAIBAAKCAQEA"}\n'
        )
        (self.repo / "config").mkdir()
        (self.repo / "config" / "app.json").write_text(line, encoding="utf-8")
        proc = self._run(self._commit("json key"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdict = json.loads(proc.stdout)
        self.assertEqual(verdict["tier"], "L4")
        self.assertIs(verdict["merge_permitted"], False)
        self.assertIn("secrets: private-key in config/app.json", verdict["reasons"])

    def test_path_with_a_space_or_a_quote_is_classified_not_refused(self) -> None:
        for name in ("my note.md", 'say "hi".md'):
            with self.subTest(name=name):
                before = _git(self.repo, "rev-parse", "HEAD")
                (self.repo / name).write_text("one\ntwo\n", encoding="utf-8")
                proc = self._run(self._commit(f"add {name}"), base=before)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                verdict = json.loads(proc.stdout)
                self.assertEqual(verdict["tier"], "T1")
                self.assertEqual(verdict["size_lines"], 2)


# ---- Round 3 (review of 758d84f). Each finding has a red test, which failed on 758d84f, and a green one.


def _added_patch(path: str, *lines: str) -> str:
    body = "".join(f"+{line}\n" for line in lines)
    return (
        f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
        f"@@ -0,0 +1,{len(lines)} @@\n" + body
    )


# Round-3 finding 2: credential names belong to the secrets class, in any case.
SECRET_NAME_CASES = (
    ".git-credentials",
    "home/.GIT-CREDENTIALS",
    "kubeconfig",
    "deploy/KubeConfig",
    "kubeconfig.yaml",
    ".kube/config",
    "infra/.KUBE/CONFIG",
    ".docker/config.json",
    "ci/.htpasswd",
    "service-account.json",
    "gcp/SERVICE-ACCOUNT.JSON",
    "terraform.tfstate",
    "infra/terraform.tfstate.backup",
    "prod.tfvars",
    "envs/PROD.TFVARS",
    "id_dsa",
    "keys/ID_DSA.pub",
    "id_ecdsa",
    "id_ed25519",
    ".netrc",
    ".pgpass",
    "home/.PGPASS",
    "secrets/app.yaml",
    "config/Secrets/db.txt",
    "a/secrets/b/c.json",
)

# Round-3 finding 5: build and dependency manifests are not allowlisted, so they are held.
BUILD_MANIFESTS = (
    "pyproject.toml",
    "package.json",
    "Dockerfile",
    "requirements.txt",
    "requirements-dev.txt",
    "services/api/Dockerfile",
)


def _secret_name_check(path: str):
    def check(self: unittest.TestCase) -> None:
        verdict = _verdict([_fc(path, 1, 0)])
        self.assertEqual(verdict["tier"], "L4", path)
        self.assertEqual(verdict["classes"], ["secrets"], path)
        self.assertIs(verdict["merge_permitted"], False, path)

    return check


def _manifest_check(path: str):
    def check(self: unittest.TestCase) -> None:
        verdict = _verdict([_fc(path, 3, 1)])
        self.assertIs(verdict["merge_permitted"], False, path)
        self.assertIn(
            f"merge held: default-deny: {path} is not on the allowlist",
            verdict["reasons"],
        )

    return check


class CredentialNameTests(unittest.TestCase):
    """One test per credential name (generated below, one method per entry of SECRET_NAME_CASES)."""


class ManifestHoldTests(unittest.TestCase):
    """One test per build or dependency manifest (generated below)."""


for _index, _path in enumerate(SECRET_NAME_CASES):
    setattr(
        CredentialNameTests, f"test_secret_name_{_index:02d}", _secret_name_check(_path)
    )
for _index, _path in enumerate(BUILD_MANIFESTS):
    setattr(ManifestHoldTests, f"test_manifest_{_index:02d}", _manifest_check(_path))


class SymlinkAndSubmoduleHoldTests(unittest.TestCase):
    """Round-3 findings 1 and 6: a symlink, a gitlink or a path under a symlinked directory holds."""

    def test_symlink_in_diff_holds_the_merge(self) -> None:
        verdict = _verdict([_fc("docs/alias.md", 1, 0, symlink=True)])
        self.assertIs(verdict["merge_permitted"], False)
        self.assertIn("merge held: symlink: path docs/alias.md", verdict["reasons"])

    def test_directory_symlink_over_workflows_holds_the_merge(self) -> None:
        # The CLI version of this check is in RoundThreeCliTests; this one is classify-level.
        verdict = _verdict(
            [
                _fc(".github/workflows", 1, 0, symlink=True),
                _fc("evil/ci.yml", 4, 0),
            ]
        )
        self.assertIs(verdict["merge_permitted"], False)
        self.assertIn("merge held: symlink: path .github/workflows", verdict["reasons"])

    def test_path_under_a_symlinked_directory_of_the_head_tree_holds(self) -> None:
        # docs/link is a symlink in the head tree, so docs/link/x.md resolves through it.
        answers = {
            "--numstat": b"1\t0\tdocs/link/x.md\x00",
            "--raw": b":000000 100644 0000000 1111111 A\x00docs/link/x.md\x00",
            "-U0": (
                b"diff --git a/docs/link/x.md b/docs/link/x.md\n--- /dev/null\n"
                b"+++ b/docs/link/x.md\n@@ -0,0 +1 @@\n+hi\n"
            ),
            "ls-tree": b"120000 blob 2222222\tdocs/link\x00",
        }

        def fake_git(repo, *args):
            for key in ("ls-tree", "--numstat", "--raw", "-U0"):
                if key in args:
                    return answers[key]
            raise AssertionError(f"unexpected git call: {args}")

        original = classify._git
        classify._git = fake_git
        try:
            files, content = classify.read_changes(ROOT, "a" * 40, "b" * 40)
        finally:
            classify._git = original
        self.assertEqual([change.path for change in files], ["docs/link/x.md"])
        self.assertTrue(files[0].parent_symlink)
        verdict = classify.classify(
            classify.parse_config(REAL_CONFIG_TEXT), files, content, [], ""
        )
        self.assertIs(verdict["merge_permitted"], False)
        self.assertIn("symlink parent: path docs/link/x.md", verdict["review"])


class RoundThreeCliTests(RepoCaseMixin, unittest.TestCase):
    """End to end on a real repository, through the CLI the gate runs."""

    def test_docs_only_pr_merges_through_the_cli(self) -> None:
        (self.repo / "docs").mkdir()
        (self.repo / "docs" / "guide.md").write_text("one\ntwo\n", encoding="utf-8")
        proc = self._run(self._commit("docs only"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdict = json.loads(proc.stdout)
        self.assertEqual(verdict["tier"], "T1")
        self.assertIs(verdict["merge_permitted"], True)

    def test_directory_symlink_over_workflows_holds_the_merge(self) -> None:
        (self.repo / "evil").mkdir()
        (self.repo / "evil" / "ci.yml").write_text("name: ci\n", encoding="utf-8")
        os.symlink("../evil", self.repo / ".github" / "workflows")
        proc = self._run(self._commit("symlink the workflows directory"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdict = json.loads(proc.stdout)
        self.assertIs(verdict["merge_permitted"], False)
        self.assertIn("symlink: path .github/workflows", verdict["review"])
        self.assertIn("merge held: symlink: path .github/workflows", verdict["reasons"])

    def test_gitlink_change_holds_the_merge(self) -> None:
        _git(
            self.repo,
            "update-index",
            "--add",
            "--cacheinfo",
            f"160000,{'1' * 40},vendor/lib",
        )
        _git(self.repo, "commit", "-q", "-m", "pin submodule")
        head = _git(self.repo, "rev-parse", "HEAD")
        proc = self._run(head)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdict = json.loads(proc.stdout)
        self.assertIs(verdict["merge_permitted"], False)
        self.assertIn("submodule: path vendor/lib", verdict["review"])


class TokenShapeTests(unittest.TestCase):
    """Round-3 finding 3: fine-grained GitHub tokens and Anthropic keys are token shapes."""

    def test_github_fine_grained_token_is_token_shape(self) -> None:
        token = "github_pat_" + "A" * 22 + "_" + "B" * 59
        patch = _added_patch("cfg.py", f'TOKEN = "{token}"')
        self.assertEqual(_hits(patch), {"token-shape": {"cfg.py"}})
        verdict = _verdict([_fc("cfg.py", 1, 0)], content=_hits(patch))
        self.assertIs(verdict["merge_permitted"], False)

    def test_anthropic_key_is_token_shape(self) -> None:
        key = "sk-ant-" + "api03-" + "C" * 40
        patch = _added_patch("cfg.py", f'KEY = "{key}"')
        self.assertEqual(_hits(patch), {"token-shape": {"cfg.py"}})
        verdict = _verdict([_fc("cfg.py", 1, 0)], content=_hits(patch))
        self.assertIs(verdict["merge_permitted"], False)


class SplitAndCaseScanTests(unittest.TestCase):
    """Round-3 finding 4: the scan reads the joined added text of a file, whitespace removed, PEM in any case."""

    def test_pem_header_split_across_two_added_lines_hits(self) -> None:
        patch = _added_patch("k.txt", "-----BEGIN OPENSSH", "PRIVATE KEY-----")
        self.assertEqual(_hits(patch), {"private-key": {"k.txt"}})

    def test_pem_header_with_a_double_space_hits(self) -> None:
        # Built at runtime, as PEM_HEADER is, so that this file holds no literal key header.
        patch = _added_patch("k.txt", "-----BEGIN" + "  OPENSSH PRIVATE KEY-----")
        self.assertEqual(_hits(patch), {"private-key": {"k.txt"}})

    def test_lowercase_pem_header_hits(self) -> None:
        patch = _added_patch("k.txt", "-----begin " + "openssh private key-----")
        self.assertEqual(_hits(patch), {"private-key": {"k.txt"}})

    def test_github_token_split_across_two_added_lines_hits(self) -> None:
        patch = _added_patch("t.txt", "TOKEN = 'ghp_" + "a" * 18, "a" * 18 + "'")
        self.assertEqual(_hits(patch), {"token-shape": {"t.txt"}})

    def test_aws_key_id_split_across_two_added_lines_hits(self) -> None:
        patch = _added_patch("t.txt", "KEY = 'AKIA" + "Q" * 8, "Q" * 8 + "'")
        self.assertEqual(_hits(patch), {"token-shape": {"t.txt"}})


class DefaultDenyTests(unittest.TestCase):
    """Owner ruling 2026-12-09: default-deny on paths. Only the allowlist merges without a person."""

    SOURCE_PATHS = (
        "agent/loop.py",
        "gateway/run.py",
        "tools/shell.py",
        "hermes_cli/main.py",
        "plugins/x/plugin.py",
    )
    ALLOWED_PATHS = (
        "docs/guide.md",
        "README.md",
        "tests/test_session.py",
        "tests/unit/test_router.py",
    )
    NOT_ALLOWED_PATHS = (
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".GITHUB/guide.md",
        "docs/.github/notes.md",
        "docs/images/diagram.png",  # Round 4: docs/ admits Markdown only (was allowed, docs/** admitted every type)
        "skills/x/SKILL.md",
        "plugins/x/skills/y/SKILL.md",
        "tests/conftest.py",
        "tests/fixtures/data.json",
        "tests/test_credentials.py",
    )

    def test_source_code_is_held_by_default_deny(self) -> None:
        for path in self.SOURCE_PATHS:
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertEqual(verdict["tier"], "T1")
                self.assertIs(verdict["merge_permitted"], False)
                self.assertEqual(verdict["off_allowlist"], [path])

    def test_docs_markdown_and_test_modules_merge_without_a_person(self) -> None:
        for path in self.ALLOWED_PATHS:
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertEqual(verdict["tier"], "T1")
                self.assertIs(verdict["merge_permitted"], True)

    def test_paths_outside_the_allowlist_or_excluded_are_held(self) -> None:
        for path in self.NOT_ALLOWED_PATHS:
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertIs(verdict["merge_permitted"], False)
                self.assertIn(
                    f"merge held: default-deny: {path} is not on the allowlist",
                    verdict["reasons"],
                )

    def test_one_path_off_the_allowlist_holds_the_whole_pr(self) -> None:
        verdict = _verdict([_fc("docs/a.md", 1, 0), _fc("agent/b.py", 1, 0)])
        self.assertIs(verdict["merge_permitted"], False)
        self.assertEqual(verdict["off_allowlist"], ["agent/b.py"])

    def test_missing_allowlist_holds_every_path(self) -> None:
        text = 'version: 1\nclasses:\n  a:\n    paths:\n      - ".env"\n'
        verdict = _verdict([_fc("docs/guide.md", 1, 0)], config_text=text)
        self.assertIs(verdict["merge_permitted"], False)

    def test_allow_paths_must_be_a_list(self) -> None:
        text = 'version: 1\nallow_paths: docs/**\nclasses:\n  a:\n    paths:\n      - ".env"\n'
        with self.assertRaisesRegex(classify.ClassifierError, "must be a list"):
            classify.parse_config(text)

    def test_size_exempt_does_not_lift_a_default_deny_hold(self) -> None:
        files = [_fc("agent/big.py", 900, 0)]
        verdict = _verdict(files, labels=["size:exempt"], body=EXEMPT_BODY)
        self.assertIs(verdict["merge_permitted"], False)

    def test_size_exempt_docs_change_merges(self) -> None:
        files = [_fc("docs/big.md", 900, 0)]
        verdict = _verdict(files, labels=["size:exempt"], body=EXEMPT_BODY)
        self.assertIs(verdict["merge_permitted"], True)


# ---- Round 4 (review of 11abba9). Each finding has a red test, which failed on 11abba9, and a green one.

GH_TOKEN = "ghp_" + "a" * 36
XOX_TOKEN = "xoxb-" + "1" * 10 + "-" + "a" * 12
# Round-4 finding 2: agent-instruction files are held at any depth, whatever the allowlist says.
AGENT_INSTRUCTION_PATHS = (
    "AGENTS.md",
    "docs/AGENTS.md",
    "pkg/sub/SOUL.md",
    "CLAUDE.md",
    "docs/claude.md",
    ".hermes.md",
    "plugins/x/.HERMES.md",
    ".cursorrules",
    "docs/.cursorrules",
)


class Round4AllowlistTests(unittest.TestCase):
    """Round-4 findings 1, 2, 5 and 6: the allowlist admits Markdown under docs/, root README files and test modules."""

    def test_agent_instruction_files_are_held_at_any_depth(self) -> None:
        for path in AGENT_INSTRUCTION_PATHS:
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertIs(verdict["merge_permitted"], False)
                self.assertIn(path, verdict["off_allowlist"])

    def test_optional_skills_are_held(self) -> None:
        verdict = _verdict([_fc("optional-skills/x/SKILL.md", 2, 1)])
        self.assertIs(verdict["merge_permitted"], False)
        self.assertEqual(verdict["off_allowlist"], ["optional-skills/x/SKILL.md"])

    def test_docs_admit_markdown_only(self) -> None:
        for path in ("docs/run.sh", "docs/tool.py", "docs/images/diagram.png"):
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertIs(verdict["merge_permitted"], False)
                self.assertEqual(verdict["off_allowlist"], [path])

    def test_credential_and_secret_names_hold_at_any_path_segment(self) -> None:
        for path in (
            "tests/credentials/test_x.py",
            "docs/credentials/setup.md",
            "docs/SECRETS/notes.md",
            "tests/secret_store/test_store.py",
        ):
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertIs(verdict["merge_permitted"], False)
                self.assertIn(path, verdict["off_allowlist"])


class Round4PathSafetyTests(unittest.TestCase):
    """Round-4 finding 7: a . or .. component, or a leading /, holds the merge."""

    def test_dot_components_and_absolute_paths_hold(self) -> None:
        for path in (
            "docs/../gateway/x.py",
            "docs/../gateway/x.md",
            "docs/./guide.md",
            "/README.md",
        ):
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertIs(verdict["merge_permitted"], False)
                self.assertIn(f"merge held: unsafe path: {path}", verdict["reasons"])

    def test_dots_inside_a_name_are_not_path_components(self) -> None:
        verdict = _verdict([_fc("docs/v1.2/guide.md", 2, 1)])
        self.assertIs(verdict["merge_permitted"], True)


class Round4TokenShapeTests(unittest.TestCase):
    """Round-4 findings 3 and 8: the squash must not drop the word boundary of gh and xox tokens; two new shapes."""

    def test_gh_token_after_authorization_bearer_matches(self) -> None:
        patch = _added_patch("cfg.py", "Authorization: Bearer " + GH_TOKEN)
        self.assertEqual(_hits(patch), {"token-shape": {"cfg.py"}})

    def test_gh_token_after_the_word_token_matches(self) -> None:
        patch = _added_patch("cfg.py", "token " + GH_TOKEN)
        self.assertEqual(_hits(patch), {"token-shape": {"cfg.py"}})

    def test_xox_token_after_bearer_matches(self) -> None:
        patch = _added_patch("cfg.py", "Bearer " + XOX_TOKEN)
        self.assertEqual(_hits(patch), {"token-shape": {"cfg.py"}})

    def test_shapes_without_a_boundary_still_match_after_a_space(self) -> None:
        # Guard: the squash touched gh and xox only; these shapes never carried a boundary test.
        lines = (
            "key " + AWS_KEY_ID,
            "token " + "github_pat_" + "A" * 22 + "_" + "B" * 59,
            "x " + "sk-ant-" + "api03-" + "C" * 40,
        )
        for line in lines:
            with self.subTest(line=line[:12]):
                self.assertEqual(
                    _hits(_added_patch("cfg.py", line)), {"token-shape": {"cfg.py"}}
                )

    def test_openai_project_key_is_token_shape(self) -> None:
        key = "sk-proj-" + "D" * 40
        patch = _added_patch("cfg.py", f'KEY = "{key}"')
        self.assertEqual(_hits(patch), {"token-shape": {"cfg.py"}})

    def test_google_api_key_is_token_shape(self) -> None:
        key = "AIza" + "E" * 35
        patch = _added_patch("cfg.py", f'KEY = "{key}"')
        self.assertEqual(_hits(patch), {"token-shape": {"cfg.py"}})


class Round4HeadBlobTests(RepoCaseMixin, unittest.TestCase):
    """Round-4 finding 4: the head blob of each changed file is scanned, so a token completed by a later PR holds."""

    def test_token_completed_by_a_later_change_holds(self) -> None:
        # The first PR put the prefix on main. This PR adds only the rest of the token, so its added lines
        # hold no token; the head blob of the file holds the whole one.
        (self.repo / "docs").mkdir()
        (self.repo / "docs" / "notes.md").write_text("token = ghp_\n", encoding="utf-8")
        before = self._commit("prefix on main")
        (self.repo / "docs" / "notes.md").write_text(
            "token = ghp_\n" + "a" * 36 + "\n", encoding="utf-8"
        )
        proc = self._run(self._commit("complete the token"), base=before)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdict = json.loads(proc.stdout)
        self.assertIs(verdict["merge_permitted"], False)
        self.assertIn("token-strings: token-shape in docs/notes.md", verdict["review"])

    def test_pem_header_completed_by_a_later_change_is_l4(self) -> None:
        (self.repo / "notes.txt").write_text(
            "-----BEGIN " + "OPENSSH\n", encoding="utf-8"
        )
        before = self._commit("first half of a key header")
        (self.repo / "notes.txt").write_text(
            "-----BEGIN " + "OPENSSH\n" + "PRIVATE KEY" + "-----\n", encoding="utf-8"
        )
        proc = self._run(self._commit("second half of the key header"), base=before)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdict = json.loads(proc.stdout)
        self.assertEqual(verdict["tier"], "L4")
        self.assertIn("secrets: private-key in notes.txt", verdict["reasons"])


# ---- Round 5 (review of 9f22243). Each finding has a red test, which failed on 9f22243, and a green one.


def _identifier(path: str) -> str:
    """A test-method suffix for ``path``: every character that is not a letter or digit becomes an underscore."""
    return "".join(char if char.isalnum() else "_" for char in path)


# Round-5 findings 1, 2 and 4: paths that merge only with a person. The cases in the first group are held by
# allow_except (or by default-deny today); the red ones were admitted on 9f22243.
R5_HELD_PATHS = (
    # Finding 1: agent instruction files are held at any depth, in any case, dotted or not.
    "HERMES.md",
    "hermes.md",
    ".HERMES.md",
    "docs/HERMES.md",
    "docs/hermes.md",
    "docs/sub/HERMES.md",
    "docs/AGENTS.override.md",
    "docs/Agents.Override.MD",
    "docs/sub/agents.override.md",
    "docs/notes.override.md",
    "docs/.HERMES.md",
    # Finding 2: a component that begins with a dot holds a README, or any Markdown, from the allowance.
    ".claude/agents/README.md",
    ".claude/commands/README.md",
    ".hermes/README.md",
    "docs/.notes/guide.md",
    # Finding 4 (owner ruling): tests/e2e and any live directory under tests/ are held, in any case.
    "tests/e2e/core/live/test_x.py",
    "tests/e2e/test_y.py",
    "tests/live/test_w.py",
    "tests/Live/test_v.py",
)
# Round-5 finding 6: a backslash in a path holds the merge as an unsafe path. docs\..\AGENTS.md is already held
# by default-deny, so the unsafe-path reason is what is asserted.
R5_BACKSLASH_PATHS = (
    "docs/..\\AGENTS.md",
    "docs\\..\\AGENTS.md",
    "docs\\guide.md",
    "docs/sub\\guide.md",
)
# Round-5 findings 2 and 4: what must still merge without a person. The top-level README, a README in an
# ordinary directory, and unit-test modules under tests/ other than e2e and live.
R5_ADMITTED_PATHS = (
    "README.md",
    "docs/guide/README.md",
    "tests/gateway/test_z.py",
    "tests/unit/test_router.py",
)


def _held_check(path: str):
    def check(self: unittest.TestCase) -> None:
        verdict = _verdict([_fc(path, 2, 1)])
        self.assertIs(verdict["merge_permitted"], False, path)
        self.assertIn(path, verdict["off_allowlist"], path)

    return check


def _unsafe_check(path: str):
    def check(self: unittest.TestCase) -> None:
        verdict = _verdict([_fc(path, 2, 1)])
        self.assertIs(verdict["merge_permitted"], False, path)
        self.assertIn(f"merge held: unsafe path: {path}", verdict["reasons"], path)

    return check


def _admitted_check(path: str):
    def check(self: unittest.TestCase) -> None:
        verdict = _verdict([_fc(path, 2, 1)])
        self.assertIs(verdict["merge_permitted"], True, path)
        self.assertEqual(verdict["off_allowlist"], [], path)

    return check


class Round5HoldTests(unittest.TestCase):
    """Round-5 findings 1, 2 and 4: instruction files, dot-named paths and e2e or live tests are held."""


class Round5UnsafePathTests(unittest.TestCase):
    """Round-5 finding 6: a backslash in a path holds the merge as an unsafe path."""


class Round5AdmitTests(unittest.TestCase):
    """Round-5 findings 2 and 4: the README at the top, and unit-test modules, still merge."""


for _index, _path in enumerate(R5_HELD_PATHS):
    setattr(
        Round5HoldTests,
        f"test_held_{_index:02d}_{_identifier(_path)}",
        _held_check(_path),
    )
for _index, _path in enumerate(R5_BACKSLASH_PATHS):
    setattr(
        Round5UnsafePathTests,
        f"test_unsafe_{_index:02d}_{_identifier(_path)}",
        _unsafe_check(_path),
    )
for _index, _path in enumerate(R5_ADMITTED_PATHS):
    setattr(
        Round5AdmitTests,
        f"test_admitted_{_index:02d}_{_identifier(_path)}",
        _admitted_check(_path),
    )


class Round5TokenShapeTests(unittest.TestCase):
    """Round-5 findings 3 and 5: a gh or xox token glued to a letter, digit or underscore still matches; two new shapes."""

    @staticmethod
    def _markdown_verdict(line: str) -> dict:
        patch = _added_patch("docs/notes.md", line)
        return _verdict([_fc("docs/notes.md", 1, 0)], content=_hits(patch))

    def _assert_held_in_markdown(self, line: str) -> None:
        verdict = self._markdown_verdict(line)
        self.assertIs(verdict["merge_permitted"], False, line[:24])
        self.assertIn("token-strings: token-shape in docs/notes.md", verdict["review"])

    def test_github_token_glued_to_a_digit_is_held_in_markdown(self) -> None:
        self._assert_held_in_markdown("token=1" + GH_TOKEN)

    def test_github_token_glued_to_an_underscore_is_held_in_markdown(self) -> None:
        self._assert_held_in_markdown("MY_" + GH_TOKEN)

    def test_plain_github_token_is_held_in_markdown(self) -> None:
        self._assert_held_in_markdown("token " + GH_TOKEN)

    def test_sk_live_key_of_24_alphanumerics_is_held_in_markdown(self) -> None:
        self._assert_held_in_markdown("key=sk_live_" + "G" * 24)

    def test_legacy_sk_key_of_48_alphanumerics_is_held_in_markdown(self) -> None:
        self._assert_held_in_markdown("key=sk-" + "F" * 48)

    def test_openai_project_key_is_still_held_in_markdown(self) -> None:
        self._assert_held_in_markdown("key=sk-proj-" + "D" * 40)

    def test_legacy_sk_shape_needs_48_alphanumerics(self) -> None:
        self.assertEqual(_hits(_added_patch("docs/notes.md", "key=sk-" + "F" * 47)), {})


class Round5CaseTests(unittest.TestCase):
    """Round-5 finding 1: the instruction-file rules match in any case, so a case variant under docs/ is held."""

    def test_uppercase_agents_override_under_docs_is_held(self) -> None:
        verdict = _verdict([_fc("docs/AGENTS.OVERRIDE.MD", 2, 1)])
        self.assertIs(verdict["merge_permitted"], False)
        self.assertIn("docs/AGENTS.OVERRIDE.MD", verdict["off_allowlist"])


# ---- Round 6 (review of f189809). Each finding has a red test, which failed on f189809, and a green one. A guard
# test passes on both sides: it locks in behaviour that must not change.


def _with_allow_except(entry: str) -> str:
    """The real config with its ``**/AGENTS.md`` allow_except line replaced by ``entry``."""
    old = '  - "**/AGENTS.md"\n'
    if old not in REAL_CONFIG_TEXT:
        raise AssertionError("risk-tiers.yml no longer has the AGENTS.md exclusion")
    return REAL_CONFIG_TEXT.replace(old, entry + "\n", 1)


# Paths the real allowlist must hold: each one is excluded by an allow_except rule.
ROUND6_EXCLUDED_PATHS = (
    "docs/AGENTS.md",
    "docs/my-secret.md",
    "skills/notes/README.md",
    "docs/.hidden/notes.md",
    "tests/e2e/test_live.py",
)


class Round6ConfigSyntaxTests(unittest.TestCase):
    """Round-6 finding 1: a trailing comment or an unclosed quote refuses the config, never glob text."""

    def test_trailing_comment_after_a_quoted_glob_is_refused(self) -> None:
        with self.assertRaisesRegex(classify.ClassifierError, "trailing"):
            classify.parse_config(_with_allow_except('  - "**/AGENTS.md"  # note'))

    def test_trailing_comment_after_a_plain_glob_is_refused(self) -> None:
        text = "version: 1\nclasses:\n  a:\n    paths:\n      - .env  # note\n"
        with self.assertRaisesRegex(classify.ClassifierError, "trailing"):
            classify.parse_config(text)

    def test_hash_glued_to_a_closing_quote_is_refused(self) -> None:
        with self.assertRaises(classify.ClassifierError):
            classify.parse_config(_with_allow_except('  - "**/AGENTS.md"#note'))

    def test_unclosed_quote_is_refused(self) -> None:
        for entry in ('  - "**/AGENTS.md', "  - '**/AGENTS.md"):
            with self.subTest(entry=entry):
                with self.assertRaisesRegex(classify.ClassifierError, "unclosed quote"):
                    classify.parse_config(_with_allow_except(entry))

    def test_text_after_a_closing_quote_is_refused(self) -> None:
        with self.assertRaisesRegex(classify.ClassifierError, "closing quote"):
            classify.parse_config(_with_allow_except('  - "**/AGENTS.md" extra'))

    def test_hash_inside_quotes_in_a_class_path_is_refused(self) -> None:
        # Round 8 reverses the round-6 guard that a quoted '#' in a class path stays legal. A '#' is outside the
        # glob allowlist (owner ruling, round 8), so a class path with one is refused.
        text = 'version: 1\nclasses:\n  a:\n    paths:\n      - "docs/#notes/**/*.md"\n'
        with self.assertRaisesRegex(
            classify.ClassifierError, "not an allowed glob character"
        ):
            classify.parse_config(text)

    def test_real_config_parses_and_its_exclusions_still_hold(self) -> None:
        # Guard: the real risk-tiers.yml has no trailing comment, so it parses and every exclusion applies.
        config = classify.parse_config(REAL_CONFIG_TEXT)
        self.assertGreater(len(config.allow_except), 0)
        for path in ROUND6_EXCLUDED_PATHS:
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertIs(verdict["merge_permitted"], False)
                self.assertIn(path, verdict["off_allowlist"])
        self.assertIs(_verdict([_fc("docs/guide.md", 2, 1)])["merge_permitted"], True)


class Round6ConfigCliTests(RepoCaseMixin, unittest.TestCase):
    """Round-6 finding 1 end to end: a refused config exits 2, so a dropped exclusion cannot pass silently."""

    def _alt_config(self, text: str) -> pathlib.Path:
        path = self.tmp / "alt-risk-tiers.yml"
        path.write_text(text, encoding="utf-8")
        return path

    def _add_agents_file(self) -> str:
        (self.repo / "docs").mkdir(exist_ok=True)
        (self.repo / "docs" / "AGENTS.md").write_text("rules\n", encoding="utf-8")
        return self._commit("agent rules")

    def test_trailing_comment_after_a_quoted_glob_fails_closed_through_the_cli(
        self,
    ) -> None:
        config = self._alt_config(_with_allow_except('  - "**/AGENTS.md"  # note'))
        proc = self._run(self._add_agents_file(), config=config)
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(proc.stdout, "")
        self.assertTrue(proc.stderr.startswith("error:"), proc.stderr)

    def test_unclosed_quote_fails_closed_through_the_cli(self) -> None:
        config = self._alt_config(_with_allow_except('  - "**/AGENTS.md'))
        proc = self._run(self._add_agents_file(), config=config)
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(proc.stdout, "")
        self.assertTrue(proc.stderr.startswith("error:"), proc.stderr)

    def test_real_config_admits_docs_markdown_and_holds_agent_instructions(
        self,
    ) -> None:
        # Guard: the real config through the CLI, as the gate runs it.
        (self.repo / "docs").mkdir()
        (self.repo / "docs" / "guide.md").write_text("guide\n", encoding="utf-8")
        guide = self._run(self._commit("guide"))
        self.assertEqual(guide.returncode, 0, guide.stderr)
        self.assertIs(json.loads(guide.stdout)["merge_permitted"], True)
        agents = json.loads(self._run(self._add_agents_file()).stdout)
        self.assertIs(agents["merge_permitted"], False)
        self.assertEqual(agents["off_allowlist"], ["docs/AGENTS.md"])


class Round6TokenShapeTests(unittest.TestCase):
    """Round-6 finding 2: Stripe test-mode keys (sk_test_) and restricted keys (rk_live_, rk_test_) are token shapes."""

    @staticmethod
    def _markdown_verdict(line: str) -> dict:
        patch = _added_patch("docs/notes.md", line)
        return _verdict([_fc("docs/notes.md", 1, 0)], content=_hits(patch))

    def _assert_held_in_markdown(self, line: str) -> None:
        verdict = self._markdown_verdict(line)
        self.assertIs(verdict["merge_permitted"], False, line[:24])
        self.assertIn("token-strings: token-shape in docs/notes.md", verdict["review"])

    def test_stripe_test_mode_secret_key_is_held_in_markdown(self) -> None:
        self._assert_held_in_markdown("key=sk_test_" + "H" * 24)

    def test_stripe_live_restricted_key_is_held_in_markdown(self) -> None:
        self._assert_held_in_markdown("key=rk_live_" + "J" * 24)

    def test_stripe_test_restricted_key_is_held_in_markdown(self) -> None:
        self._assert_held_in_markdown("key=rk_test_" + "J" * 24)

    def test_stripe_keys_need_24_characters_after_the_prefix(self) -> None:
        # Guard: one length floor for every Stripe prefix, sk_live_ included.
        for prefix in ("sk_live_", "sk_test_", "rk_live_", "rk_test_"):
            with self.subTest(prefix=prefix):
                patch = _added_patch("docs/notes.md", "key=" + prefix + "K" * 23)
                self.assertEqual(_hits(patch), {})


# ---- Round 7 (review of 4fff4dc). A '#' that is not a comment must refuse the config, never sit in a glob that
# matches nothing. An unquoted '#' is refused anywhere; a '#' in an allow_paths or allow_except entry is refused
# quoted or not. Each finding has a red test, which failed on 4fff4dc, and a green one. A guard passes on both sides.


def _with_allow_paths_entry(entry: str) -> str:
    """The real config with ``entry`` added as the first allow_paths item."""
    old = "allow_paths:\n"
    if REAL_CONFIG_TEXT.count(old) != 1:
        raise AssertionError("risk-tiers.yml no longer has one allow_paths list")
    return REAL_CONFIG_TEXT.replace(old, old + entry + "\n", 1)


class Round7HashSyntaxTests(unittest.TestCase):
    """Round-7 finding: a '#' outside a comment is refused, so no exclusion or path is read with a silent '#'."""

    def test_unquoted_hash_glued_to_an_allow_except_glob_is_refused(self) -> None:
        with self.assertRaisesRegex(classify.ClassifierError, "'#'"):
            classify.parse_config(_with_allow_except("  - **/AGENTS.md#note"))

    def test_quoted_hash_with_a_space_in_an_allow_except_glob_is_refused(self) -> None:
        with self.assertRaisesRegex(classify.ClassifierError, "'#'"):
            classify.parse_config(_with_allow_except('  - "**/AGENTS.md # note"'))

    def test_quoted_hash_glued_in_an_allow_except_glob_is_refused(self) -> None:
        with self.assertRaisesRegex(classify.ClassifierError, "'#'"):
            classify.parse_config(_with_allow_except('  - "**/AGENTS.md#note"'))

    def test_unquoted_hash_in_an_allow_paths_glob_is_refused(self) -> None:
        with self.assertRaisesRegex(classify.ClassifierError, "'#'"):
            classify.parse_config(_with_allow_paths_entry("  - docs/x.md#frag"))

    def test_quoted_hash_in_an_allow_paths_glob_is_refused(self) -> None:
        # No real config line or test needs a '#' in allow_paths, so a quoted one is refused too (fail closed).
        with self.assertRaisesRegex(classify.ClassifierError, "'#'"):
            classify.parse_config(_with_allow_paths_entry('  - "docs/x.md # frag"'))

    def test_unquoted_hash_in_a_class_path_is_refused(self) -> None:
        text = "version: 1\nclasses:\n  a:\n    paths:\n      - docs/x#y\n"
        with self.assertRaisesRegex(classify.ClassifierError, "'#'"):
            classify.parse_config(text)

    def test_unquoted_hash_in_a_plain_text_value_is_refused(self) -> None:
        text = "version: 1\nclasses:\n  a:\n    description: review#y\n    paths:\n      - .env\n"
        with self.assertRaisesRegex(classify.ClassifierError, "'#'"):
            classify.parse_config(text)

    def test_real_config_still_parses_and_holds_agent_instruction_files(self) -> None:
        # Guard: the real risk-tiers.yml has no '#' outside a comment line, so it parses and its exclusions hold.
        classify.parse_config(REAL_CONFIG_TEXT)
        for path in ("docs/AGENTS.md", "docs/HERMES.md"):
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertIs(verdict["merge_permitted"], False)
                self.assertIn(path, verdict["off_allowlist"])
        self.assertIs(_verdict([_fc("docs/guide.md", 2, 1)])["merge_permitted"], True)


class Round7HashSyntaxCliTests(RepoCaseMixin, unittest.TestCase):
    """Round-7 finding end to end: a refused config exits 2 with nothing on stdout, so the gate reads a refusal."""

    def _alt_config(self, text: str) -> pathlib.Path:
        path = self.tmp / "alt-risk-tiers.yml"
        path.write_text(text, encoding="utf-8")
        return path

    def _add_docs_file(self, name: str) -> str:
        (self.repo / "docs").mkdir(exist_ok=True)
        (self.repo / "docs" / name).write_text("text\n", encoding="utf-8")
        return self._commit(f"add {name}")

    def _assert_refused(self, proc: subprocess.CompletedProcess[str]) -> None:
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(proc.stdout, "")
        self.assertTrue(proc.stderr.startswith("error:"), proc.stderr)

    def test_unquoted_hash_in_allow_except_fails_closed_through_the_cli(self) -> None:
        config = self._alt_config(_with_allow_except("  - **/AGENTS.md#note"))
        self._assert_refused(self._run(self._add_docs_file("AGENTS.md"), config=config))

    def test_quoted_hash_in_allow_except_fails_closed_through_the_cli(self) -> None:
        config = self._alt_config(_with_allow_except('  - "**/AGENTS.md # note"'))
        self._assert_refused(self._run(self._add_docs_file("AGENTS.md"), config=config))

    def test_unquoted_hash_in_allow_paths_fails_closed_through_the_cli(self) -> None:
        config = self._alt_config(_with_allow_paths_entry("  - docs/x.md#frag"))
        self._assert_refused(self._run(self._add_docs_file("guide.md"), config=config))


# ---- Round 8 (review of cf5ae27). Owner ruling: every glob, path and class value in risk-tiers.yml may hold only
# ASCII letters, digits and _ - . / * ? [ ] ! { } , @ + ~ after quote stripping. Anything else refuses the config
# (exit 2): '#', spaces, tabs, CR, NBSP, form feed, U+2028 and every other non-ASCII character. Each finding has a
# red test, which failed on cf5ae27, and a green one. A guard passes on both sides.

# Round 9 removed [ ] { } ! from the allowlist (see the Round 9 section at the end of this file), so they are not in GLOB_ALLOWED.
GLOB_ALLOWED = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-./*?,@+~"
)


def _with_real_entry(anchor: str, entry: str) -> str:
    """The real config with the line ``entry`` added after the one line ``anchor`` (both with their newline)."""
    if REAL_CONFIG_TEXT.count(anchor) != 1:
        raise AssertionError(f"risk-tiers.yml no longer has the line {anchor!r} once")
    return REAL_CONFIG_TEXT.replace(anchor, anchor + entry + "\n", 1)


class Round8GlobAllowlistTests(unittest.TestCase):
    """Round-8 ruling, config level: a value outside the glob allowlist refuses the file, in every glob list."""

    def test_quoted_hash_in_a_review_path_is_refused(self) -> None:
        text = (
            'version: 1\nclasses:\n  a:\n    paths:\n      - ".env"\n'
            'review:\n  b:\n    paths:\n      - "docs/x.md # note"\n'
        )
        with self.assertRaisesRegex(
            classify.ClassifierError, "not an allowed glob character"
        ):
            classify.parse_config(text)

    def test_fullwidth_hash_glued_to_an_allow_except_glob_is_refused(self) -> None:
        # U+FF03 is not '#' to the comment check, so before round 8 it stayed in the glob and dropped the exclusion.
        # Round 9: an unquoted value is checked for printable ASCII before anything else, so the unquoted form gives
        # that reason. The quoted form, which keeps its text, still gives the glob reason. Each form names its own.
        cases = (
            ("  - **/AGENTS.md\uff03note", "printable ASCII"),
            ('  - "**/AGENTS.md\uff03note"', "not an allowed glob character"),
        )
        for entry, reason in cases:
            with self.subTest(entry=entry):
                with self.assertRaisesRegex(classify.ClassifierError, reason):
                    classify.parse_config(_with_allow_except(entry))

    def test_carriage_return_inside_a_quoted_glob_is_refused(self) -> None:
        with self.assertRaisesRegex(classify.ClassifierError, "carriage return"):
            classify.parse_config(_with_allow_except('  - "docs/x\ry.md"'))

    def test_crlf_line_endings_are_refused(self) -> None:
        # Round 8 refuses any CR in the config, so a CRLF file is refused until it is saved with LF.
        text = REAL_CONFIG_TEXT.replace("version: 1\n", "version: 1\r\n", 1)
        with self.assertRaisesRegex(classify.ClassifierError, "carriage return"):
            classify.parse_config(text)

    def test_space_inside_a_quoted_glob_is_refused(self) -> None:
        with self.assertRaisesRegex(
            classify.ClassifierError, "not an allowed glob character"
        ):
            classify.parse_config(
                _with_allow_paths_entry('  - "docs/my notes/**/*.md"')
            )

    def test_tab_inside_a_quoted_glob_is_refused(self) -> None:
        # Guard: _tokenize already refuses a tab on any config line, so this passes on both sides.
        with self.assertRaises(classify.ClassifierError):
            classify.parse_config(
                _with_allow_paths_entry('  - "docs/my\tnotes/**/*.md"')
            )

    def test_non_breaking_space_and_other_non_ascii_characters_are_refused(
        self,
    ) -> None:
        for char in ("\u00a0", "\u2028", "\x0c", "\u3000", "\u200b", "\u00e9"):
            with self.subTest(char=hex(ord(char))):
                with self.assertRaisesRegex(
                    classify.ClassifierError, "not an allowed glob character"
                ):
                    classify.parse_config(
                        _with_allow_paths_entry(f'  - "docs/x{char}y.md"')
                    )

    def test_every_allowed_character_is_accepted(self) -> None:
        # Guard: a value built from every allowed character parses, in allow_paths and in a class path, and the
        # compiled glob matches a path that spells the same characters.
        value = "docs/" + GLOB_ALLOWED + "/*.md"
        literal = "docs/" + GLOB_ALLOWED + "/x.md"
        config = classify.parse_config(_with_allow_paths_entry(f'  - "{value}"'))
        self.assertTrue(config.allow_paths[0].fullmatch(literal))
        class_text = f'version: 1\nclasses:\n  a:\n    paths:\n      - "{value}"\n'
        spec = classify.parse_config(class_text).classes["a"]
        self.assertTrue(spec.paths[0].fullmatch(literal))

    def test_brackets_braces_and_bang_are_refused_in_every_glob_list(self) -> None:
        # Round 9, finding 1: glob_regex escapes [ ] { } ! as literal text, so an exclusion written with one of them
        # matched nothing and dropped silently. Each one now refuses the config (exit 2) in every glob list.
        for char in "[]{}!":
            value = f"docs/x{char}y.md"
            cases = (
                ("allow_paths", _with_allow_paths_entry(f'  - "{value}"')),
                (
                    "allow_except",
                    _with_real_entry('  - "**/*secret*/**"\n', f'  - "**/x{char}y"'),
                ),
                (
                    "classes",
                    f'version: 1\nclasses:\n  a:\n    paths:\n      - "{value}"\n',
                ),
                (
                    "review",
                    'version: 1\nclasses:\n  a:\n    paths:\n      - ".env"\n'
                    f'review:\n  b:\n    paths:\n      - "{value}"\n',
                ),
                (
                    "generated",
                    'version: 1\ngenerated:\n  - "' + value + '"\n'
                    'classes:\n  a:\n    paths:\n      - ".env"\n',
                ),
            )
            for where, text in cases:
                with self.subTest(char=char, where=where):
                    with self.assertRaisesRegex(
                        classify.ClassifierError, "not an allowed glob character"
                    ):
                        classify.parse_config(text)

    def test_real_config_parses_and_its_agent_instruction_files_are_held(self) -> None:
        # Guard: the real risk-tiers.yml uses only allowed characters, so it parses. docs/AGENTS.md and docs/HERMES.md
        # are held, and docs/guide.md is permitted.
        classify.parse_config(REAL_CONFIG_TEXT)
        for path in ("docs/AGENTS.md", "docs/HERMES.md"):
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertIs(verdict["merge_permitted"], False)
                self.assertIn(path, verdict["off_allowlist"])
        self.assertIs(_verdict([_fc("docs/guide.md", 2, 1)])["merge_permitted"], True)


class Round8GlobAllowlistCliTests(RepoCaseMixin, unittest.TestCase):
    """Round-8 ruling end to end: a refused config exits 2 with nothing on stdout, so the gate reads a refusal."""

    def _alt_config(self, text: str) -> pathlib.Path:
        path = self.tmp / "alt-risk-tiers.yml"
        path.write_bytes(text.encode("utf-8"))
        return path

    def _add_docs_file(self, name: str) -> str:
        (self.repo / "docs").mkdir(exist_ok=True)
        (self.repo / "docs" / name).write_text("text\n", encoding="utf-8")
        return self._commit(f"add {name}")

    def _assert_refused(
        self, proc: subprocess.CompletedProcess[str], reason: str
    ) -> None:
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(proc.stdout, "")
        self.assertTrue(proc.stderr.startswith("error:"), proc.stderr)
        self.assertIn(reason, proc.stderr)

    def test_quoted_hash_in_a_class_path_fails_closed_through_the_cli(self) -> None:
        text = _with_real_entry(
            '      - ".github/risk-tiers.yml"\n', '      - "docs/x.md # note"'
        )
        proc = self._run(self._add_docs_file("guide.md"), config=self._alt_config(text))
        self._assert_refused(proc, "not an allowed glob character")

    def test_quoted_hash_in_a_review_path_fails_closed_through_the_cli(self) -> None:
        text = _with_real_entry(
            '      - ".github/workflows/**"\n', '      - "docs/x.md # note"'
        )
        proc = self._run(self._add_docs_file("guide.md"), config=self._alt_config(text))
        self._assert_refused(proc, "not an allowed glob character")

    def test_fullwidth_hash_glued_to_an_allow_except_glob_fails_closed_through_the_cli(
        self,
    ) -> None:
        # Before round 8 this exits 0 with merge_permitted true, because docs/AGENTS.md is no longer excluded.
        text = _with_allow_except('  - "**/AGENTS.md\uff03note"')
        proc = self._run(
            self._add_docs_file("AGENTS.md"), config=self._alt_config(text)
        )
        self._assert_refused(proc, "not an allowed glob character")

    def test_lone_carriage_return_before_a_hash_fails_closed_through_the_cli(
        self,
    ) -> None:
        # Before round 8 read_text turned the CR into a line break, so the '#' line was a comment and the
        # classifier exited 0.
        text = REAL_CONFIG_TEXT.replace(
            '  - "**/AGENTS.md"\n', '  - "**/AGENTS.md"\r# note\n', 1
        )
        proc = self._run(
            self._add_docs_file("AGENTS.md"), config=self._alt_config(text)
        )
        self._assert_refused(proc, "carriage return")

    def test_space_inside_a_quoted_glob_fails_closed_through_the_cli(self) -> None:
        text = _with_allow_paths_entry('  - "docs/my notes/**/*.md"')
        proc = self._run(self._add_docs_file("guide.md"), config=self._alt_config(text))
        self._assert_refused(proc, "not an allowed glob character")


# ---- Round 9 (review of 5250d60). Two findings, each with a red test that fails on 5250d60 and a green one.
# Finding 1 (HIGH, fail-open): [ ] { } ! were on the allowlist, but glob_regex escapes them as literal text, so an
# exclusion written with one of them matched nothing and the file it was meant to hold was permitted. They are refused
# now, and the allowlist is ASCII letters, digits and _ - . / * ? , @ + ~.
# Finding 2 (LOW): an unquoted value was trimmed with Python strip(), which also removes NBSP, U+2028 and the other
# Unicode spaces, so an edge character was dropped with exit 0. Only spaces are trimmed now, and an unquoted value
# that holds a character outside printable ASCII is refused. Quoted values keep their refusal.


class Round9BracketCliTests(RepoCaseMixin, unittest.TestCase):
    """Round-9 finding 1, end to end: a bracket, brace or bang in an exclusion refuses the config (exit 2)."""

    def _alt_config(self, text: str) -> pathlib.Path:
        path = self.tmp / "alt-risk-tiers.yml"
        path.write_bytes(text.encode("utf-8"))
        return path

    def _add_docs_file(self, name: str) -> str:
        (self.repo / "docs").mkdir(exist_ok=True)
        (self.repo / "docs" / name).write_text("text\n", encoding="utf-8")
        return self._commit(f"add {name}")

    def _assert_refused(
        self, proc: subprocess.CompletedProcess[str], reason: str
    ) -> None:
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(proc.stdout, "")
        self.assertTrue(proc.stderr.startswith("error:"), proc.stderr)
        self.assertIn(reason, proc.stderr)

    def test_bracket_in_an_allow_except_glob_fails_closed_through_the_cli(self) -> None:
        text = _with_real_entry('  - "**/*secret*/**"\n', '  - "**/*[Ss]ecret*"')
        proc = self._run(
            self._add_docs_file("secret.md"), config=self._alt_config(text)
        )
        self._assert_refused(proc, "not an allowed glob character")

    def test_brace_in_an_allow_except_glob_fails_closed_through_the_cli(self) -> None:
        text = _with_real_entry('  - "**/*secret*/**"\n', '  - "docs/{a,b}.md"')
        proc = self._run(self._add_docs_file("a.md"), config=self._alt_config(text))
        self._assert_refused(proc, "not an allowed glob character")

    def test_bang_in_an_allow_except_glob_fails_closed_through_the_cli(self) -> None:
        text = _with_real_entry('  - "**/*secret*/**"\n', '  - "!"')
        proc = self._run(self._add_docs_file("guide.md"), config=self._alt_config(text))
        self._assert_refused(proc, "not an allowed glob character")

    def test_comma_glob_in_allow_paths_is_still_accepted_through_the_cli(self) -> None:
        # Guard: a comma has no special meaning in glob_regex, so it stays on the allowlist.
        text = _with_allow_paths_entry('  - "docs/a,b.md"')
        proc = self._run(self._add_docs_file("a,b.md"), config=self._alt_config(text))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIs(json.loads(proc.stdout)["merge_permitted"], True)

    def test_real_config_still_parses_and_holds_the_agent_files(self) -> None:
        # Guard: the real risk-tiers.yml parses, docs/AGENTS.md and docs/HERMES.md are held, docs/guide.md is permitted.
        proc = self._run(self._add_docs_file("guide.md"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIs(json.loads(proc.stdout)["merge_permitted"], True)
        classify.parse_config(REAL_CONFIG_TEXT)
        for path in ("docs/AGENTS.md", "docs/HERMES.md"):
            with self.subTest(path=path):
                verdict = _verdict([_fc(path, 2, 1)])
                self.assertIs(verdict["merge_permitted"], False)
                self.assertIn(path, verdict["off_allowlist"])


class Round9EdgeWhitespaceTests(unittest.TestCase):
    """Round-9 finding 2: an unquoted value that holds a non-printable-ASCII character is refused, never trimmed."""

    def test_unquoted_value_with_a_trailing_nbsp_is_refused(self) -> None:
        text = _with_real_entry('  - "**/*secret*/**"\n', "  - **/ghost.md\u00a0")
        with self.assertRaisesRegex(classify.ClassifierError, "printable ASCII"):
            classify.parse_config(text)

    def test_unquoted_value_with_a_leading_u2028_is_refused(self) -> None:
        text = _with_real_entry('  - "**/*secret*/**"\n', "  - \u2028**/ghost.md")
        with self.assertRaisesRegex(classify.ClassifierError, "printable ASCII"):
            classify.parse_config(text)

    def test_edge_unicode_whitespace_is_refused_in_every_unquoted_position(
        self,
    ) -> None:
        cases = (
            (
                "allow_paths value, trailing U+2028",
                _with_allow_paths_entry("  - docs/x.md\u2028"),
            ),
            (
                "list item, NBSP after the dash",
                _with_allow_paths_entry("  - \u00a0docs/x.md"),
            ),
            (
                "quoted value, NBSP after the closing quote",
                _with_allow_paths_entry('  - "docs/x.md"\u00a0'),
            ),
            (
                "key value, trailing NBSP",
                'version: 1\u00a0\nclasses:\n  a:\n    paths:\n      - ".env"\n',
            ),
            (
                "key and value separator, NBSP",
                'version:\u00a01\nclasses:\n  a:\n    paths:\n      - ".env"\n',
            ),
            (
                "key line, trailing NBSP after the colon",
                'version: 1\nrepo:\u00a0x\nclasses:\n  a:\n    paths:\n      - ".env"\n',
            ),
        )
        for where, text in cases:
            with self.subTest(where=where):
                with self.assertRaises(classify.ClassifierError):
                    classify.parse_config(text)

    def test_comma_glob_is_accepted_and_matches_its_path(self) -> None:
        # Guard: docs/a,b.md is an allow_paths entry that matches its own path and permits it.
        text = _with_allow_paths_entry('  - "docs/a,b.md"')
        config = classify.parse_config(text)
        self.assertTrue(config.allow_paths[0].fullmatch("docs/a,b.md"))
        self.assertIs(
            _verdict([_fc("docs/a,b.md", 1, 0)], config_text=text)["merge_permitted"],
            True,
        )


if __name__ == "__main__":
    unittest.main()
