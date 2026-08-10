from argparse import Namespace
import importlib.util
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_all_experiments.py"
SPEC = importlib.util.spec_from_file_location("run_all_experiments", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
SCRIPT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCRIPT)


def test_recorded_command_is_complete_and_machine_independent() -> None:
    args = Namespace(
        output_directory=Path("artifacts/results"),
        trials=12,
        max_components=100,
        minimum_components=20,
        gaussian_tolerance=0.1,
        logistic_tolerance=0.2,
        alpha=0.05,
        seed=42,
    )

    command = SCRIPT._recorded_command(args)

    assert command[:2] == ["python", "scripts/run_all_experiments.py"]
    assert command[command.index("--trials") + 1] == "12"
    assert command[command.index("--seed") + 1] == "42"
    assert "/Volumes/" not in " ".join(command)


def test_provenance_helpers_return_json_safe_metadata() -> None:
    provenance = SCRIPT._git_provenance()
    blas = SCRIPT._blas_metadata()

    assert set(provenance) == {"commit", "tracked_files_dirty"}
    assert provenance["commit"] is None or isinstance(provenance["commit"], str)
    assert isinstance(provenance["tracked_files_dirty"], bool)
    assert set(blas) == {"name", "version", "found", "configuration"}
    assert all(
        value is None or isinstance(value, (str, bool)) for value in blas.values()
    )
