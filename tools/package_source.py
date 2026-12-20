"""Package the editable Android Studio project without machine-local files."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
output = root / "dist/VisualObservationLab-AndroidStudio-source.zip"
files = [
    root / name for name in (
        "settings.gradle.kts", "build.gradle.kts", "gradle.properties",
        "gradlew", "gradlew.bat", ".gitignore", "README.md",
        "app/build.gradle.kts", "app/proguard-rules.pro", "app/.gitignore"
    )
]
for directory in ("gradle", "app/src", "tools"):
    files.extend(p for p in (root / directory).rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
output.parent.mkdir(parents=True, exist_ok=True)
with ZipFile(output, "w", ZIP_DEFLATED) as archive:
    for path in sorted(set(files)):
        archive.write(path, Path("VisualObservationLab") / path.relative_to(root))
print(output)
