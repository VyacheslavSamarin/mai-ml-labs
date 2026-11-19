"""Выполняет лабораторные по порядку и обновляет результаты в ноутбуках."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    root = Path(__file__).resolve().parent
    notebooks = sorted(root.glob("0[1-6]_*.ipynb"))
    for path in notebooks:
        book = nbformat.read(path, as_version=4)
        NotebookClient(book, timeout=600, kernel_name="python3").execute(cwd=str(root))
        nbformat.write(book, path)
        print(f"{path.name}: выполнен", flush=True)


if __name__ == "__main__":
    main()
