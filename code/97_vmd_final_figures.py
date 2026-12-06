import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "output" / "figures"
SIDECAR = "figure_sources.json"
EXTS = ("png", "pdf")
final_names = ("stimuli", "transitions", "channels", "dual", "representations", "safeguards")
FINAL_NAMES = final_names
FIGURE1_BUILDER = "framework4"
FIGURE1_STEMS = {"old": "vm_fig_stimuli", "dual": "vmd_fig_stimuli", "all": "vmd_fig_stimuli_all", "framework": "vmd_fig_framework", "framework3": "vmd_fig_framework3", "framework4": "vmd_fig_framework4"}
FIGURE4_BUILDER = "simple"
FIGURE4_STEMS = {"old": "vmd_fig_dual", "simple": "vmd_fig_dual_simple"}
STEM_OF = {"transitions": "vm_fig_transitions", "channels": "vm_fig_channels", "representations": "vm_fig_representations", "safeguards": "vm_fig_safeguards"}
BUILDER_OF_PREFIX = (("vmd_fig_framework4", "code/98c_vmd_framework4.py"), ("vmd_fig_framework3", "code/98_vmd_framework3.py"), ("vmd_fig_dual_simple", "code/98b_vmd_dual_figure_simple.py"),
                     ("vmd_fig_", "code/96_vmd_figures.py"), ("vm_fig_", "code/79_vm_figures.py"))


def mapping(figure1=None, figure4=None):
    option = FIGURE1_BUILDER if figure1 is None else figure1
    if option not in FIGURE1_STEMS:
        raise ValueError(f"unknown builder {option!r} for Figure 1; the options are {', '.join(repr(k) for k in FIGURE1_STEMS)}")
    option4 = FIGURE4_BUILDER if figure4 is None else figure4
    if option4 not in FIGURE4_STEMS:
        raise ValueError(f"unknown builder {option4!r} for Figure 4; the options are {', '.join(repr(k) for k in FIGURE4_STEMS)}")
    stems = {"stimuli": FIGURE1_STEMS[option], "dual": FIGURE4_STEMS[option4], **STEM_OF}
    return tuple((stems[name], f"Figure{i}") for i, name in enumerate(final_names, 1))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(src_dir, dest_dir, figure1=None, figure4=None):
    src_dir, dest_dir = Path(src_dir), Path(dest_dir)
    return [(src_dir / f"{stem}.{ext}", dest_dir / f"{fig}.{ext}") for stem, fig in mapping(figure1, figure4) for ext in EXTS]


def unusable_sources(pairs):
    bad = []
    for src, _ in pairs:
        if not src.exists():
            bad.append(f"{src} (missing)")
        elif not src.is_file():
            bad.append(f"{src} (not a regular file)")
        elif src.stat().st_size == 0:
            bad.append(f"{src} (empty)")
    return bad


def read_sidecar(dest_dir):
    p = Path(dest_dir) / SIDECAR
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def classify(dst, src_hash, recorded):
    if not dst.exists():
        return "new"
    dst_hash = sha256_file(dst)
    if dst_hash == src_hash:
        return "unchanged"
    entry = recorded.get(dst.name)
    if isinstance(entry, dict) and entry.get("sha256") == dst_hash:
        return "updated"
    return "replaced an unrecorded file"


def builders_of(bad_names):
    scripts = []
    for name in bad_names:
        for prefix, script in BUILDER_OF_PREFIX:
            if name.startswith(prefix):
                if script not in scripts:
                    scripts.append(script)
                break
    return scripts


def refuse(bad, n_files, out_err):
    print(f"REFUSED: {len(bad)} of {n_files} source files are missing or empty; nothing was copied and no sidecar was written:", file=out_err)
    for line in bad:
        print(f"  {line}", file=out_err)
    scripts = builders_of([Path(line.rsplit(" (", 1)[0]).name for line in bad])
    if scripts:
        print(f"Build the missing figures with {' and '.join(scripts)} first.", file=out_err)


def is_real_folder(dest_dir):
    try:
        return Path(dest_dir).resolve() == Path(FIG_DIR).resolve()
    except OSError:
        return False


def run(src_dir=None, dest_dir=None, check_only=False, out=None, err=None, real=False, figure1=None, figure4=None):
    out = out or sys.stdout
    err = err or sys.stderr
    src_dir = FIG_DIR if src_dir is None else src_dir
    dest_dir = FIG_DIR if dest_dir is None else dest_dir
    if not check_only and is_real_folder(dest_dir) and not real:
        print("REFUSED: the destination is output/figures; nothing is written there without --real (use --out DIR for a scratch folder).", file=err)
        return 2
    pairs = plan(src_dir, dest_dir, figure1, figure4)
    bad = unusable_sources(pairs)
    recorded = read_sidecar(dest_dir)
    if bad:
        refuse(bad, len(pairs), err)
        return 1
    hashes = {src: sha256_file(src) for src, _ in pairs}
    if check_only:
        print(f"Check only (nothing is written): sources in {src_dir}, destination {dest_dir}", file=out)
        for src, dst in pairs:
            state = classify(dst, hashes[src], recorded)
            note = {"new": "absent in the destination", "unchanged": "identical to its source",
                    "updated": "an earlier copy of this source; the source has changed since",
                    "replaced an unrecorded file": "NOT a copy of this source (an earlier set or a hand edit)"}[state]
            print(f"{dst.name:<14} {hashes[src]}  <- {src.name}  [{note}]", file=out)
        return 0

    Path(dest_dir).mkdir(parents=True, exist_ok=True)
    states = {dst: classify(dst, hashes[src], recorded) for src, dst in pairs}
    staged = []
    try:
        for src, dst in pairs:
            tmp = dst.with_name(f".{dst.name}.tmp")
            shutil.copyfile(src, tmp)
            staged.append((tmp, dst))
            if sha256_file(tmp) != hashes[src]:
                raise OSError(f"the copy of {src.name} does not match the source byte for byte")
    except OSError as e:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        print(f"FAILED: {e}; no Figure<n> file was changed.", file=err)
        return 2
    for tmp, dst in staged:
        os.replace(tmp, dst)

    sidecar = {dst.name: {"source": src.name, "sha256": hashes[src]} for src, dst in pairs}
    tmp = Path(dest_dir) / f".{SIDECAR}.tmp"
    tmp.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, Path(dest_dir) / SIDECAR)
    for src, dst in pairs:
        print(f"{dst.name:<14} {hashes[src]}  <- {src.name}  ({states[dst]})", file=out)
    print(f"Copied {len(pairs)} files to {dest_dir}; sidecar {SIDECAR} written.", file=out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="a scratch folder for the Figure<n> files and the sidecar (not output/figures)")
    ap.add_argument("--real", action="store_true", help="write into output/figures")
    ap.add_argument("--src", default=None, help="folder holding the source figures (default output/figures)")
    ap.add_argument("--figure1", default=None, help="which builder gives Figure 1 for this run: old, dual, all, framework, framework3 or framework4 (default: the constant FIGURE1_BUILDER)")
    ap.add_argument("--figure4", default=None, help="which builder gives Figure 4 for this run: old or simple (default: the constant FIGURE4_BUILDER)")
    ap.add_argument("--check-only", action="store_true", help="write nothing; list sources, hashes and the state of the destination")
    a = ap.parse_args(argv)
    if a.out is not None and a.real:
        print("REFUSED: --out and --real are two destinations; give one of them.", file=sys.stderr)
        return 2
    if a.out is None and not a.real and not a.check_only:
        print("REFUSED: no destination. Give --out DIR (a scratch folder) or --real (write output/figures).", file=sys.stderr)
        return 2
    if a.out is not None and is_real_folder(a.out):
        print("REFUSED: --out names output/figures; use --real to write there.", file=sys.stderr)
        return 2
    dest = FIG_DIR if a.real or a.out is None else Path(a.out)
    try:
        mapping(a.figure1, a.figure4)
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    return run(a.src, dest, a.check_only, real=a.real, figure1=a.figure1, figure4=a.figure4)


if __name__ == "__main__":
    sys.exit(main())
