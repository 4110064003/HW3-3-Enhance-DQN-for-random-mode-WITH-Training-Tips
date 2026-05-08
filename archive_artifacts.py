import shutil
from pathlib import Path
import glob

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)

# Patterns to move
patterns = ["*.pth", "gridworld_path.png", "training_*.txt", "training_log*.txt"]

moved = []
for pat in patterns:
    for p in ROOT.glob(pat):
        if p.is_file():
            dest = ART / p.name
            try:
                shutil.move(str(p), str(dest))
                moved.append((p.name, dest))
            except Exception as e:
                print(f"Failed to move {p}: {e}")

# Move lightning logs directory if exists
logs_dir = ROOT / "logs"
if logs_dir.exists() and logs_dir.is_dir():
    dest_logs = ART / "logs"
    try:
        shutil.move(str(logs_dir), str(dest_logs))
        moved.append(("logs", dest_logs))
    except Exception as e:
        print(f"Failed to move logs: {e}")

if moved:
    print("Moved files:")
    for name, dest in moved:
        print(f" - {name} -> {dest}")
else:
    print("No artifact files found to move.")
