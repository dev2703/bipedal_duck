"""CLI entry points behind `make sweep|pid|lqr` must exit 0, so CI covers their gates."""

from scripts import lqr_lab, pid_lab, torque_sweep


def test_sweep_cli_passes() -> None:
    """Base and Edge sweeps pass every step up to the head payload budget."""
    assert torque_sweep.run_sweep() == 0


def test_pid_lab_cli_passes() -> None:
    """Every must-pass PD/PID row in the PID lab passes."""
    assert pid_lab.run_lab() == 0


def test_lqr_lab_cli_passes() -> None:
    """Every must-pass PID/LQR scenario in the LQR lab passes."""
    assert lqr_lab.run_lab() == 0
