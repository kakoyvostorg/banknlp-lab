from __future__ import annotations

from banknlp.experiments.budget import BudgetGuard


def test_budget_guard_enforces_optional_and_hard_gates() -> None:
    guard = BudgetGuard()
    assert guard.may_start(0, 60, optional=False)
    assert not guard.may_start(4 * 3600 + 21 * 60, 60, optional=True)
    assert guard.save_only(4 * 3600 + 40 * 60)
    assert guard.projected_cost(5 * 3600) == 842.4
