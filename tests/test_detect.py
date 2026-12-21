# sdcat, Apache-2.0 license
# Filename: sdcat/tests/test_detect.py
# Description:    Test the detect command.
import os
import sys
import tempfile
from pathlib import Path
import subprocess


def run_detect(data_dir: Path, scale: int) -> int:
    """Test the detect command.
    :param data_dir: The directory containing the test data.
    :param scale: The scale to use for detection.
    :return: The number of detections.
    """
    return run_detect_with_args(data_dir, scale, [])


def run_detect_with_args(data_dir: Path, scale: int, extra_args: list) -> int:
    """Test the detect command with additional arguments.
    :param data_dir: The directory containing the test data.
    :param scale: The scale to use for detection.
    :param extra_args: Additional arguments to pass to the detect command.
    :return: The number of detections.
    """

    # Get the root directory of the project
    root_dir = Path(__file__).parent.parent / "sdcat"

    num_detections = 0
    # Run in temporary directory
    temp_dir = os.getenv("TMPDIR", tempfile.gettempdir())
    with tempfile.TemporaryDirectory(dir=temp_dir) as tmp_dir:
        # Run sdcat
        proc = subprocess.Popen(
            [
                sys.executable,
                f"{root_dir}/__main__.py",
                "detect",
                "--skip-sahi",
                "--scale-percent",
                str(scale),
                "--save-dir",
                tmp_dir,
                "--image-dir",
                data_dir.as_posix(),
            ]
            + extra_args,
            stdout=subprocess.PIPE,
        )

        # Wait for the process to finish
        proc.wait(5000)

        # Verify that the process finished successfully
        assert proc.returncode == 0

        # The output should have a total of num_detections lines, including 1 for the header
        # Data is filtered after detection and put in the det_filtered directory
        out_path = Path(tmp_dir) / "det_filtered"
        for file in out_path.rglob("*.csv"):
            with open(file) as f:
                lines = f.readlines()
                num_detections = len(lines) - 1
                break

    return num_detections


def test_bird():
    """Test that sdcat can detect the correct number of targets in a drone image with birds"""

    data_path = Path(__file__).parent / "data" / "bird"
    num_detections = run_detect(data_path, 25)
    print(f"Found {num_detections} in test_bird")
    assert num_detections == 16


def test_pinniped():
    """Test that sdcat can detect the correct number of targets in a drone images with pinnipeds and waves"""

    data_path = Path(__file__).parent / "data" / "pinniped"
    num_detections = run_detect(data_path, 60)
    print(f"Found {num_detections} in test_pinniped")
    assert num_detections == 53


def test_plankton():
    """Test that sdcat can detect the correct number of targets in an image with plankton"""

    data_path = Path(__file__).parent / "data" / "plankton"
    num_detections = run_detect(data_path, 80)
    print(f"Found {num_detections} in test_plankton")
    assert num_detections == 774


def test_detect_model_override_yolo26():
    """Test that --model flag is accepted and passed through the detect command"""
    data_path = Path(__file__).parent / "data" / "bird"
    num_detections = run_detect_with_args(data_path, 25, ["--model", "MBARI-org/mbari-1m-single-class-yolo26s"])
    print(f"Found {num_detections} in test_detect_model_override_yolo26")
    assert num_detections == 16

def test_mbari_yolo26s():
    """Test that --model flag is accepted and passed through the detect command"""
    data_path = Path(__file__).parent / "data" / "rov"
    num_detections = run_detect_with_args(data_path, 25, ["--model", "MBARI-org/mbari-1m-single-class-yolo26s"])
    print(f"Found {num_detections} in test_mbari_yolo26s")
    assert num_detections == 16


if __name__ == "__main__":
    test_bird()
    test_pinniped()
    test_plankton()
    test_detect_model_override_yolo26()
    print("All tests passed")
