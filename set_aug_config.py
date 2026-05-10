"""
set_aug_config.py
=================
Manages the occluder-paste patch in ultralytics' dataset.py.

Subcommands:
    status       Show whether patch is installed / enabled, and current params.
    install      Insert the patch block + hook call into dataset.py. Idempotent.
                 Patch starts in DISABLED state. Use 'on' to enable.
    uninstall    Remove the patch block and hook call. Idempotent.
    on           Set _OCC_AUG_ENABLED = True.
    off          Set _OCC_AUG_ENABLED = False.
    tune         Adjust _OCC_AUG_P_AUG / _OCC_AUG_LEVEL / _OCC_AUG_POOL in place.

Typical workflow:
    python set_aug_config.py install   # one-time
    python set_aug_config.py on        # before B+Aug training
    yolo segment train ...             # B+Aug run
    python set_aug_config.py off       # before B-alone ablation
    yolo segment train ...             # B-alone run

The patch loads the occluder pool ONCE at module import time (before fork),
so dataloader workers inherit it via Linux copy-on-write. RAM cost ~= pool size.
"""

import argparse
import re
import sys
from pathlib import Path

BEGIN = "# === BEGIN OCCLUDER AUG (managed by set_aug_config.py -- do not edit by hand) ==="
END   = "# === END OCCLUDER AUG ==="
HOOK_LINE_TAG = "# === OCCLUDER AUG HOOK ==="
RETURN_LINE = "        return label\n"

DEFAULT_USER_DIR = "/root/cv_agriculture"
DEFAULT_POOL = "/root/cv_agriculture/occluder_pool.pkl"


def find_dataset_py() -> Path:
    """Locate ultralytics' dataset.py on disk."""
    try:
        import ultralytics.data.dataset as _ds
    except ImportError:
        sys.exit("ultralytics is not installed in the current python env")
    return Path(_ds.__file__)


def make_patch_block(p_aug: float, level_filter: str, pool_path: str,
                     user_dir: str, base_seed: int, enabled: bool) -> str:
    return f'''{BEGIN}
import sys as _occ_sys
_OCC_AUG_USER_DIR = {user_dir!r}
if _OCC_AUG_USER_DIR not in _occ_sys.path:
    _occ_sys.path.insert(0, _OCC_AUG_USER_DIR)
try:
    import occluder_aug as _occ_mod
    _OCC_AUG_IMPORTABLE = True
except Exception as _e:
    print(f"[occluder_aug] import failed: {{_e}}", flush=True)
    _OCC_AUG_IMPORTABLE = False

_OCC_AUG_ENABLED = {enabled!r}
_OCC_AUG_P_AUG = {p_aug}
_OCC_AUG_LEVEL = {level_filter!r}
_OCC_AUG_POOL = {pool_path!r}
_OCC_AUG_BASE_SEED = {base_seed}

_OCC_AUG_CTX = None
if _OCC_AUG_ENABLED and _OCC_AUG_IMPORTABLE:
    try:
        _OCC_AUG_CTX = _occ_mod.UltralyticsOccContext(
            pool_path=_OCC_AUG_POOL,
            p_aug=_OCC_AUG_P_AUG,
            level_filter=_OCC_AUG_LEVEL,
            base_seed=_OCC_AUG_BASE_SEED,
        )
        print(f"[occluder_aug] loaded pool: {{len(_OCC_AUG_CTX.pool)}} occluders, "
              f"p_aug={{_OCC_AUG_P_AUG}}, level={{_OCC_AUG_LEVEL}}", flush=True)
    except Exception as _e:
        print(f"[occluder_aug] init failed: {{_e}}", flush=True)
        _OCC_AUG_CTX = None

def _occ_aug_hook(_self, _label):
    if _OCC_AUG_CTX is None:
        return _label
    if not getattr(_self, "augment", False):
        return _label
    return _OCC_AUG_CTX.apply(_label)
{END}
'''


# =====================================================================
# Subcommands
# =====================================================================
def cmd_status(args, ds_path: Path, ds_text: str):
    print(f"dataset.py: {ds_path}")
    has_block = BEGIN in ds_text
    has_hook = HOOK_LINE_TAG in ds_text
    print(f"patch block: {'INSTALLED' if has_block else 'NOT INSTALLED'}")
    print(f"hook call:   {'INSTALLED' if has_hook else 'NOT INSTALLED'}")
    if not has_block:
        return
    for k in ("_OCC_AUG_ENABLED", "_OCC_AUG_P_AUG", "_OCC_AUG_LEVEL",
              "_OCC_AUG_POOL", "_OCC_AUG_BASE_SEED"):
        m = re.search(rf"^{k} = (.+)$", ds_text, re.M)
        if m:
            print(f"  {k} = {m.group(1)}")


def cmd_install(args, ds_path: Path, ds_text: str):
    if BEGIN in ds_text:
        print("Patch block already installed -- nothing to do.")
        print("Use 'tune' to adjust params, 'on'/'off' to toggle.")
        return

    # sanity: confirm the hook anchor exists exactly once
    n_anchors = ds_text.count(RETURN_LINE)
    if n_anchors != 1:
        sys.exit(
            f"Expected exactly one occurrence of\n  {RETURN_LINE!r}\n"
            f"in dataset.py, found {n_anchors}. Aborting (ultralytics version "
            "may have changed). Patch this script's RETURN_LINE constant."
        )

    block = make_patch_block(
        p_aug=args.p_aug,
        level_filter=args.level_filter,
        pool_path=args.pool,
        user_dir=args.user_dir,
        base_seed=args.base_seed,
        enabled=False,  # always start disabled
    )

    # 1) Insert patch block just before the first top-level class definition
    lines = ds_text.split("\n")
    insert_at = None
    for i, line in enumerate(lines):
        if line.startswith("class "):
            insert_at = i
            break
    if insert_at is None:
        sys.exit("Could not find any top-level 'class ' in dataset.py")
    new_lines = lines[:insert_at] + [block, ""] + lines[insert_at:]
    new_text = "\n".join(new_lines)

    # 2) Insert the hook call line just before `return self.update_labels_info(label)`
    hook_call = f"        label = _occ_aug_hook(self, label)  {HOOK_LINE_TAG}"
    new_text = new_text.replace(
        RETURN_LINE,
        f"{hook_call}\n{RETURN_LINE}",
        1,
    )

    backup = ds_path.with_suffix(ds_path.suffix + ".bak")
    if not backup.exists():
        backup.write_text(ds_text)
        print(f"Wrote backup: {backup}")
    ds_path.write_text(new_text)
    print(f"Installed patch into {ds_path} (state: DISABLED)")
    print("Run 'set_aug_config.py on' to activate.")


def cmd_uninstall(args, ds_path: Path, ds_text: str):
    new_text = ds_text
    # remove patch block (incl. trailing newline)
    block_pat = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n?", re.S)
    new_text = block_pat.sub("", new_text)
    # remove hook call line
    hook_pat = re.compile(rf"^.*{re.escape(HOOK_LINE_TAG)}.*\n", re.M)
    new_text = hook_pat.sub("", new_text)

    if new_text == ds_text:
        print("Nothing to uninstall.")
        return
    ds_path.write_text(new_text)
    print(f"Uninstalled patch from {ds_path}")


def _require_installed(ds_text: str):
    if BEGIN not in ds_text:
        sys.exit("Patch not installed. Run 'install' first.")


def cmd_on(args, ds_path: Path, ds_text: str):
    _require_installed(ds_text)
    new_text = re.sub(r"^_OCC_AUG_ENABLED = .+$",
                      "_OCC_AUG_ENABLED = True", ds_text, flags=re.M)
    ds_path.write_text(new_text)
    print("_OCC_AUG_ENABLED = True")


def cmd_off(args, ds_path: Path, ds_text: str):
    _require_installed(ds_text)
    new_text = re.sub(r"^_OCC_AUG_ENABLED = .+$",
                      "_OCC_AUG_ENABLED = False", ds_text, flags=re.M)
    ds_path.write_text(new_text)
    print("_OCC_AUG_ENABLED = False")


def cmd_tune(args, ds_path: Path, ds_text: str):
    _require_installed(ds_text)
    new_text = ds_text
    changed = []
    if args.p_aug is not None:
        new_text = re.sub(r"^_OCC_AUG_P_AUG = .+$",
                          f"_OCC_AUG_P_AUG = {args.p_aug}", new_text, flags=re.M)
        changed.append(f"p_aug={args.p_aug}")
    if args.level_filter is not None:
        new_text = re.sub(r"^_OCC_AUG_LEVEL = .+$",
                          f"_OCC_AUG_LEVEL = {args.level_filter!r}", new_text, flags=re.M)
        changed.append(f"level={args.level_filter}")
    if args.pool is not None:
        new_text = re.sub(r"^_OCC_AUG_POOL = .+$",
                          f"_OCC_AUG_POOL = {args.pool!r}", new_text, flags=re.M)
        changed.append(f"pool={args.pool}")
    if not changed:
        print("Nothing to change. Pass --p-aug / --level-filter / --pool.")
        return
    ds_path.write_text(new_text)
    print("Tuned: " + ", ".join(changed))


# =====================================================================
# CLI
# =====================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="show patch state and current params")

    pi = sub.add_parser("install", help="insert patch block + hook call (idempotent)")
    pi.add_argument("--p-aug", type=float, default=0.3)
    pi.add_argument("--level-filter", default="whole",
                    choices=["whole", "part", "both"])
    pi.add_argument("--pool", default=DEFAULT_POOL)
    pi.add_argument("--user-dir", default=DEFAULT_USER_DIR,
                    help="dir on sys.path that contains occluder_aug.py")
    pi.add_argument("--base-seed", type=int, default=42)

    sub.add_parser("uninstall", help="remove patch block and hook call")
    sub.add_parser("on", help="set _OCC_AUG_ENABLED = True")
    sub.add_parser("off", help="set _OCC_AUG_ENABLED = False")

    pt = sub.add_parser("tune", help="adjust params in place")
    pt.add_argument("--p-aug", type=float, default=None)
    pt.add_argument("--level-filter", default=None,
                    choices=["whole", "part", "both"])
    pt.add_argument("--pool", default=None)

    args = p.parse_args()

    ds_path = find_dataset_py()
    ds_text = ds_path.read_text()

    {
        "status": cmd_status,
        "install": cmd_install,
        "uninstall": cmd_uninstall,
        "on": cmd_on,
        "off": cmd_off,
        "tune": cmd_tune,
    }[args.cmd](args, ds_path, ds_text)


if __name__ == "__main__":
    main()