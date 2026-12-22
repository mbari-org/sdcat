# sdcat, Apache-2.0 license
# Filename: sdcat/tests/test_cluster.py
# Description: Test the cluster commands.
import os
import pathlib
import sys
import tempfile
from pathlib import Path
import subprocess

MODEL = "facebook/dino-vits8"


def _root_dir() -> Path:
    return Path(__file__).parent.parent / "sdcat"


def test_cluster_roi_with_model():
    """Test that cluster roi works with --model override"""
    data_path = Path(__file__).parent / "data" / "unknowncluster"
    root_dir = _root_dir()

    temp_dir = os.getenv("TMPDIR", tempfile.gettempdir())
    with tempfile.TemporaryDirectory(dir=temp_dir) as tmp_dir:

        proc = subprocess.Popen(
            [
                sys.executable,
                f"{root_dir}/__main__.py",
                "cluster",
                "roi",
                "--roi-dir",
                data_path.as_posix(),
                "--save-dir",
                tmp_dir,
                "--model",
                MODEL,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        proc.wait(300)

        assert proc.returncode == 0

        output_csvs = list(Path(tmp_dir).rglob("*_cluster_detections.csv"))
        assert len(output_csvs) > 0, f"No cluster output CSV found in {tmp_dir}"


def test_cluster_det_with_model():
    """Test that cluster detections works with --model override"""
    image_path = Path(__file__).parent / "data" / "compas" / "raw" / "1696956808510038.png"
    root_dir = _root_dir()

    temp_dir = os.getenv("TMPDIR", tempfile.gettempdir())
    with tempfile.TemporaryDirectory(dir=temp_dir) as tmp_dir:
        det_dir = Path(tmp_dir) / "det"
        det_dir.mkdir()
        csv_path = det_dir / "test.csv"
        csv_path.write_text(
            "image_path,class,score,area,saliency,x,y,xx,xy,w,h,cluster,image_width,image_height\n"
            f"{image_path},Unknown,0.91,17883,-1,0.493,0.630,0.562,0.722,0.069,0.092,-1,1936,1456\n"
            f"{image_path},Unknown,0.64,14107,-1,0.067,0.117,0.125,0.203,0.059,0.085,-1,1936,1456\n"
            f"{image_path},Unknown,0.57,79263,-1,0.270,0.108,0.396,0.331,0.126,0.223,-1,1936,1456\n"
        )

        save_dir = Path(tmp_dir) / "out"
        proc = subprocess.Popen(
            [
                sys.executable,
                f"{root_dir}/__main__.py",
                "cluster",
                "detections",
                "--det-dir",
                det_dir.as_posix(),
                "--save-dir",
                save_dir.as_posix(),
                "--model",
                MODEL,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        proc.wait(300)

        assert proc.returncode == 0

        # 3 detections is below HDBSCAN's min_cluster_size so no summary CSV is written,
        # but crops + embeddings confirm the full pipeline (including --model override) ran
        output_crops = list(save_dir.rglob("crops/**/*.png"))
        assert len(output_crops) > 0, f"No crop images found in {save_dir}"


if __name__ == "__main__":
    test_cluster_roi_with_model()
    test_cluster_det_with_model()
    print("All tests passed")
