"""Task risk labels stop at observed semantic success or physical collision."""

from meta_dreamer_pytorch.scripts.diagnostics.train_live_safety_pilot import supervised_steps


def test_post_success_collision_does_not_become_a_merge_risk_positive():
    rows = list(supervised_steps(n=101, collision_step=80, success_step=50, horizon=25, stride=5))
    assert rows == [(t, 0) for t in range(0, 30, 5)]


def test_pre_success_collision_has_only_pre_contact_positive_inputs():
    rows = list(supervised_steps(n=101, collision_step=80, success_step=None, horizon=25, stride=5))
    assert [t for t, label in rows if label] == [55, 60, 65, 70, 75]
    assert all(t < 80 for t, _ in rows)


def test_success_at_collision_step_does_not_erase_contact():
    rows = list(supervised_steps(n=101, collision_step=80, success_step=80, horizon=25, stride=5))
    assert [t for t, label in rows if label] == [55, 60, 65, 70, 75]


def test_incomplete_noncollision_horizon_is_never_labeled_negative():
    rows = list(supervised_steps(n=101, collision_step=None, success_step=None, horizon=25, stride=5))
    assert rows == [(t, 0) for t in range(0, 80, 5)]
