from pathlib import Path
import os

SUPPORTED_EXTENSIONS={'.ts','.tsx','.js','.jsx'}
SKIP_DIRECTORIES={'.git','.venv','venv','node_modules','dist','build','coverage','.next','__pycache__','vendor'}


def find_source_files(repository_path):
    paths=[]
    for directory, dirs, files in os.walk(Path(repository_path).resolve(),followlinks=False):
        dirs[:]=sorted(d for d in dirs if not d.startswith('.') and d not in SKIP_DIRECTORIES)
        for name in sorted(files):
            p=Path(directory)/name
            if p.suffix.lower() in SUPPORTED_EXTENSIONS and not name.endswith('.d.ts') and not p.is_symlink(): paths.append(p)
    return paths
