"""A kernel OOM kill of one worker child must not stop the generated gateway unit.

Managed workers raise their own ``oom_score_adj`` so the kernel picks them first. Under systemd's
default ``OOMPolicy=stop`` that kill takes the whole unit, gateway included.
"""

from __future__ import annotations

import pytest

from hermes_cli import gateway as gateway_cli


def _unit(monkeypatch, tmp_path, system: bool) -> str:
    if system:
        monkeypatch.setattr(
            gateway_cli, "_system_service_identity",
            lambda _user: ("service", "service", str(tmp_path / "account"), 1001),
        )
        monkeypatch.setattr(gateway_cli, "_hermes_home_for_target_user", lambda _home: str(tmp_path / "home"))
    return gateway_cli.generate_systemd_unit(system=system, run_as_user="service" if system else None)


@pytest.mark.parametrize("system", [False, True])
def test_generated_unit_keeps_running_after_a_child_is_oom_killed(monkeypatch, tmp_path, system):
    unit = _unit(monkeypatch, tmp_path, system)

    service = unit.split("[Service]\n", 1)[1].split("\n[Install]", 1)[0]
    assert [line for line in service.splitlines() if line.startswith("OOMPolicy=")] == ["OOMPolicy=continue"]


@pytest.mark.parametrize("system", [False, True])
def test_unit_installed_without_the_policy_is_outdated_once_then_current(monkeypatch, tmp_path, system):
    unit_path = tmp_path / "hermes-gateway.service"
    monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: unit_path)
    monkeypatch.setattr(gateway_cli, "_sync_hermes_home_from_systemd_unit", lambda **_: None)
    unit = _unit(monkeypatch, tmp_path, system)

    unit_path.write_text(unit.replace("OOMPolicy=continue\n", ""), encoding="utf-8")
    assert gateway_cli.systemd_unit_is_current(system=system) is False

    # What a refresh writes: it must compare as current, or every start would rewrite it again.
    unit_path.write_text(gateway_cli.generate_systemd_unit(system=system, run_as_user="service" if system else None),
                         encoding="utf-8")
    assert gateway_cli.systemd_unit_is_current(system=system) is True
