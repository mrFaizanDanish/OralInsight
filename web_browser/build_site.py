"""Builds the website version: plain files for any web space, no Python on the server.

    python web_browser/build_site.py OUT_FOLDER --ort FOLDER_OF_ONNXRUNTIME_WEB [--keep-models]

--ort is the unpacked npm package "onnxruntime-web". --keep-models reuses the ONNX files already in OUT_FOLDER.
Try it on this computer with:  python web_browser/try_site.py OUT_FOLDER
"""
import argparse
import json
import shutil
from pathlib import Path

import rules

HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / "web" / "static"
ENGINE = {"ort.wasm.min.js": "ort.wasm.min.js", "ort.webgpu.min.js": "ort.webgpu.min.js",
          # renamed from .mjs: many web spaces send that ending with a type browsers refuse
          "ort-wasm-simd-threaded.mjs": "ort-wasm-simd-threaded.js", "ort-wasm-simd-threaded.wasm": "ort-wasm-simd-threaded.wasm",
          "ort-wasm-simd-threaded.asyncify.mjs": "ort-wasm-simd-threaded.asyncify.js",
          "ort-wasm-simd-threaded.asyncify.wasm": "ort-wasm-simd-threaded.asyncify.wasm"}
HTACCESS = """# Oral Insight, website version (Apache and LiteSpeed)
AddType application/wasm .wasm
AddType application/octet-stream .onnx
AddType font/woff2 .woff2
<IfModule mod_headers.c>
  Header set Cross-Origin-Opener-Policy "same-origin"
  Header set Cross-Origin-Embedder-Policy "require-corp"
  Header set X-Content-Type-Options "nosniff"
  <FilesMatch "\\.(html|js|css|json)$">
    Header set Cache-Control "no-cache"
  </FilesMatch>
  <FilesMatch "\\.(onnx|wasm)$">
    Header set Cache-Control "public, max-age=31536000, immutable"
  </FilesMatch>
</IfModule>
<IfModule mod_deflate.c>
  AddOutputFilterByType DEFLATE text/html text/css application/javascript text/javascript application/json image/svg+xml application/wasm
</IfModule>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--ort", type=Path, required=True)
    parser.add_argument("--keep-models", action="store_true")
    options = parser.parse_args()
    out, ai = options.out.resolve(), options.out.resolve() / "ai"
    (ai / "ort").mkdir(parents=True, exist_ok=True)
    if not (options.keep_models and (ai / "models.json").is_file()):
        import export_models                                  # needs the ONNX tools, the rest does not
        export_models.main(ai / "models")
        shutil.move(ai / "models" / "models.json", ai / "models.json")
    shutil.copytree(STATIC, out / "static", dirs_exist_ok=True)
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    mark = '<script src="static/app.js" defer></script>'
    if page.count(mark) != 1:
        raise SystemExit("index.html has changed: the line that loads app.js was not found")
    page = page.replace(mark, '<script src="static/local.js" defer></script>\n' + mark)
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / "static" / "index.html").unlink()
    shutil.copy2(HERE / "local.js", out / "static")
    shutil.copy2(HERE / "sw.js", out)
    shutil.copy2(HERE.parent / "desktop" / "icon.ico", out / "favicon.ico")
    for name in ("worker.js", "logic.js", "pixels.js"):
        shutil.copy2(HERE / name, ai)
    (ai / "rules.json").write_text(json.dumps(rules.collect(), ensure_ascii=False, separators=(",", ":")))
    for source, target in ENGINE.items():
        shutil.copy2(options.ort / "dist" / source, ai / "ort" / target)
    (out / ".htaccess").write_text(HTACCESS)
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out}: {sum(1 for p in out.rglob('*') if p.is_file())} files, {total / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
