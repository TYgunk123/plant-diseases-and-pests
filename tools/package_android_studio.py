"""Package editable Android sources and trained plant model without local caches."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
files = [
    root / name for name in (
        "settings.gradle.kts", "build.gradle.kts", "gradle.properties",
        "gradlew", "gradlew.bat", ".gitignore", "README.md", "PLANT_MODEL.md",
        "app/build.gradle.kts", "app/proguard-rules.pro", "app/.gitignore",
    )
]
for folder in ("gradle", "app/src", "tools/model_pipeline"):
    files.extend(p for p in (root / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
files.extend(p for p in (root / "training-output/plant_transfer").glob("*") if p.is_file())
files.append(Path(__file__).resolve())
files.append(root / "tools/check_16kb.py")
destination = root / "VisualObservationLab-AndroidStudio.zip"
with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
    for path in sorted(set(files)):
        if path.is_file():
            archive.write(path, "VisualObservationLab/" + path.relative_to(root).as_posix())
print(destination)
