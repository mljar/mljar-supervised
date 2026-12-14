"""Recapture an exported report at high resolution, preserving its HTML and scores."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_directory", type=Path)
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--chrome", default="google-chrome")
    args = parser.parse_args()
    if args.scale < 1:
        parser.error("--scale must be positive")
    directory = args.report_directory.resolve()
    evidence_path = directory / "evidence.json"
    evidence = json.loads(evidence_path.read_text())
    report = directory / "report.html"
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    if digest != evidence["report_sha256"]:
        raise ValueError("Report does not match the recorded source hash")
    html = report.read_text()
    model = evidence["model"]
    selector = json.dumps(f'[aria-label="Open report for {model}"]')
    click = f"<script>document.querySelector({selector}).click();</script>"
    heights = {"leaderboard": 680, "model": 1040}
    width = evidence["capture_width"]
    captures = {}
    with tempfile.TemporaryDirectory(prefix="mljar-readme-capture-") as temporary:
        temporary = Path(temporary)
        for name, height in heights.items():
            page = temporary / f"{name}.html"
            page.write_text(html if name == "leaderboard" else html.replace("</body>", click + "</body>"))
            destination = directory / f"{name}@{args.scale}x.png"
            subprocess.run([
                args.chrome, "--headless", "--disable-gpu",
                "--disable-background-networking", "--no-first-run",
                "--no-default-browser-check", "--hide-scrollbars",
                f"--force-device-scale-factor={args.scale}", "--virtual-time-budget=3000",
                f"--user-data-dir={temporary / name}",
                f"--window-size={width},{height}",
                f"--screenshot={destination}", page.as_uri(),
            ], check=True, capture_output=True, timeout=60)
            captures[name] = {
                "file": destination.name,
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            }
    evidence.update({
        "capture_browser": subprocess.check_output([args.chrome, "--version"], text=True).strip(),
        "capture_device_scale_factor": args.scale,
        "capture_heights": heights,
        "high_resolution_captures": captures,
    })
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Captured {len(captures)} report views at {args.scale}× resolution; HTML unchanged.")


if __name__ == "__main__":
    main()
