#!/bin/sh
# de2-entrypoint <command> [args...]
#   serve        the web application on 0.0.0.0:${PORT:-8610} (sign-in on: <data root>/signin.toml)
#   check        print the resolved paths and whether each mount is there, then exit
#   de2 ARGS...  any other de2 command (python -m de2 ARGS...), e.g. `docker exec de2-de2-1 de2-entrypoint de2 status X`
#   sh           a shell
set -eu

require_dir() {  # refuse to start against a missing mount instead of writing into the image
  for d in "$@"; do
    [ -d "$d" ] || { echo "de2: required directory $d is missing (is the mount up?)" >&2; exit 78; }
  done
}

command="${1:-serve}"; [ $# -gt 0 ] && shift
case "$command" in
  serve)
    require_dir "$DE2_DATA_ROOT"
    [ -f "$DE2_DATA_ROOT/signin.toml" ] || echo "de2: no $DE2_DATA_ROOT/signin.toml: nobody can sign in" >&2
    exec python -m de2 serve --host 0.0.0.0 --port "${PORT:-8610}" "$@" ;;
  check)
    python - <<'EOF'
import os
from pathlib import Path
from data_engine import site_paths
from data_engine.config import load_site
from de2.workspace import DATA_ROOT, datasets
site = load_site()
print("data root      ", DATA_ROOT, DATA_ROOT.is_dir())
print("recordings     ", datasets())
print("DE2_PATH_MAP   ", site_paths.mapping())
for name in ("data_management", "autofit", "engine"):
    p = Path(site.interpreter(name)); print(f"interpreter {name:16}", p, p.is_file())
print("site config    ", os.environ.get("DATA_ENGINE_CONFIG"), "publish_real_store_cleared =",
      site.values.get("publish_real_store_cleared"))
for d in ("/drive/mydrive/FitnessData", "/drive/data", "/drive/gpuq", "/refdata/cvat_labeling_data"):
    print(f"mount {d:28}", os.path.isdir(d))
EOF
    ;;
  de2) exec python -m de2 "$@" ;;
  sh|bash) exec /bin/sh "$@" ;;
  *) sed -n '2,6p' "$0"; exit 64 ;;
esac
