"""Test taskgen/disguise.py.

usage: test_disguise.py [--src <deepspeed package dir>] [--scratch DIR] [--keep]

Light CPU work only (a few seconds per check, about half a minute in total).
Everything is written below --scratch (default: a new directory in the system
temp dir, removed at the end unless --keep).

  a  run the tool twice, the two output trees are byte-identical
  b  every output file parses (ast) and has no forbidden string (find_leaks)
  c  the token map is injective and no new token existed in the original package
     (the two words of COLLISION_ALLOWLIST are checked separately, see below)
  d  fresh process: import fleetrain and the renamed optimizer module, the
     original package is not imported
  e  functional smoke test on CPU: two training steps through the renamed engine
     and optimizer, compared with the same two steps through the original library
  f  apply_text / apply_path on the sample of the task description
  g  extra: line numbers and Python token structure are unchanged, apply_text is
     idempotent, load_map reproduces build_map, --modules ships the right subset
"""
import argparse
import ast
import filecmp
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize

sys.dont_write_bytecode = True  # do not leave __pycache__ next to the tool
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import disguise  # noqa: E402

TOOL = os.path.join(HERE, "disguise.py")
DEFAULT_SRC = os.path.join(ROOT, ".venv", "lib", "python%d.%d" % sys.version_info[:2], "site-packages", "deepspeed")
OPT_MODULE_OLD = "deepspeed.runtime.zero.stage_1_and_2"
OPT_PATH_OLD = "deepspeed/runtime/zero/stage_1_and_2.py"
OPT_PATH_NEW = "fleetrain/runtime/shard/flat_optimizer.py"
SAMPLE = ('ds_config = {"zero_optimization": {"stage": 1, "overlap_comm": True, "contiguous_gradients": True, '
          '"reduce_bucket_size": 150000}}; import deepspeed; self.ipg_buffer[self.ipg_index]; '
          'DeepSpeedZeroOptimizer.average_tensor()')

RESULTS = []


def report(label, ok, detail):
    RESULTS.append(ok)
    print("%s %s  %s" % (label, "PASS" if ok else "FAIL", detail))
    sys.stdout.flush()


def tree_files(top):
    out = []
    for dirpath, dirnames, filenames in os.walk(top):
        dirnames.sort()
        for fn in sorted(filenames):
            out.append(os.path.relpath(os.path.join(dirpath, fn), top).replace(os.sep, "/"))
    return sorted(out)


def read(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def run_tool(src, out, modules_file=None):
    cmd = [sys.executable, "-B", TOOL, "--src", src, "--out", out]
    if modules_file:
        cmd += ["--modules", modules_file]
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)


def child_env(scratch):
    """Environment for processes that import the library: keep every cache file inside the scratch dir."""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TORCH_EXTENSIONS_DIR"] = os.path.join(scratch, "torch_extensions")
    env["TRITON_CACHE_DIR"] = os.path.join(scratch, "triton_cache")
    env["CUDA_VISIBLE_DEVICES"] = ""  # CPU only
    for k in ("PYTHONPATH", "DS_ACCELERATOR", "FT_ACCELERATOR"):
        env.pop(k, None)
    return env


def code_structure(text):
    """Python token structure without names: (type, row) of every token except comments and blank-line tokens,
    plus the text of operators / numbers."""
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type in (tokenize.COMMENT, tokenize.NL):
            continue
        keep_text = tok.string if tok.type in (tokenize.OP, tokenize.NUMBER) else ""
        out.append((tok.type, tok.start[0], tok.end[0], keep_text))
    return out


# The training script of the smoke test, written against the ORIGINAL names.  The renamed
# version is produced with disguise.apply_text, exactly as the task builder will do.
SMOKE_TEMPLATE = r'''
import importlib, json, os, socket, sys
sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK="0", WORLD_SIZE="1", LOCAL_RANK="0")
extra_path = sys.argv[1]
if extra_path:
    sys.path.insert(0, extra_path)
import torch
import deepspeed
# The CPU backend would JIT-compile a C++ shared-memory helper here (needs ninja + the C++
# sources, neither is available).  Returning None is what the library itself does when the
# helper is not available (e.g. on the CUDA backend).
importlib.import_module("deepspeed.comm.torch").build_shm_op = lambda: None
from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
ds_config = {
    "train_micro_batch_size_per_gpu": 4,
    "steps_per_print": 1,
    "optimizer": {"type": "SGD", "params": {"lr": 0.1}},
    "zero_optimization": {"stage": 2, "overlap_comm": True, "contiguous_gradients": True, "reduce_bucket_size": 100},
    "zero_allow_untested_optimizer": True,
}
engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=ds_config)
opt = engine.optimizer
assert isinstance(opt, DeepSpeedZeroOptimizer), type(opt)
assert opt.overlap_comm is True and opt.contiguous_gradients is True and opt.reduce_bucket_size == 100

counts = [0, 0, 0]
slots = []
n_buffers = []
orig_average_tensor = opt.average_tensor
orig_reduce_ipg_grads = opt.reduce_ipg_grads
orig_bucket = opt.reduce_independent_p_g_buckets_and_remove_grads
def average_tensor(tensor):
    counts[0] += 1
    slots.append(opt.ipg_index)
    n_buffers.append(len(opt.ipg_buffer))
    return orig_average_tensor(tensor)
def reduce_ipg_grads():
    counts[1] += 1
    return orig_reduce_ipg_grads()
def reduce_independent_p_g_buckets_and_remove_grads(param, i):
    counts[2] += 1
    return orig_bucket(param, i)
opt.average_tensor = average_tensor
opt.reduce_ipg_grads = reduce_ipg_grads
opt.reduce_independent_p_g_buckets_and_remove_grads = reduce_independent_p_g_buckets_and_remove_grads

x = torch.randn(4, 8); y = torch.randn(4, 4)
before = [p.detach().clone() for p in model.parameters()]
losses = []
for step in range(2):
    loss = torch.nn.functional.mse_loss(engine(x), y)
    engine.backward(loss)
    engine.step()
    losses.append(float(loss))
changed = [bool((a != b.detach()).any()) for a, b in zip(before, model.parameters())]
checksum = float(sum(p.detach().double().sum() for p in model.parameters()))
roots = sorted(set(m.split(".")[0] for m in sys.modules if m.split(".")[0] in ("deepspeed", "fleetrain")))
print("RESULT " + json.dumps({"losses": losses, "checksum": checksum, "changed": changed, "counts": counts,
                              "slots": slots, "n_buffers": n_buffers, "optimizer_class": type(opt).__name__,
                              "optimizer_module": type(opt).__module__, "roots": roots,
                              "version": deepspeed.__version__}))
'''


def parse_result(proc_output):
    for line in proc_output.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--scratch", default=None, help="directory for all outputs (default: a new temp dir)")
    ap.add_argument("--keep", action="store_true", help="keep the output directory")
    args = ap.parse_args()
    src = os.path.abspath(args.src)
    parent = args.scratch or tempfile.gettempdir()
    os.makedirs(parent, exist_ok=True)
    work = tempfile.mkdtemp(prefix="disguise_test_", dir=parent)
    try:
        run_checks(src, work)
    finally:
        if args.keep:
            print("kept: %s" % work)
        else:
            shutil.rmtree(work, ignore_errors=True)
    print("%d/%d checks passed" % (sum(RESULTS), len(RESULTS)))
    return 0 if all(RESULTS) else 1


def run_checks(src, work):
    out1, out2 = os.path.join(work, "out1"), os.path.join(work, "out2")

    # ---- a: deterministic ------------------------------------------------------------------
    p1, p2 = run_tool(src, out1), run_tool(src, out2)
    if p1.returncode != 0 or p2.returncode != 0:
        report("a", False, "tool failed: %s" % (p1.stdout + p2.stdout).strip()[:2000])
        return
    files1, files2 = tree_files(out1), tree_files(out2)
    _, mismatch, errors = filecmp.cmpfiles(out1, out2, files1, shallow=False)
    report("a", files1 == files2 and not mismatch and not errors,
           "two runs: %d files each, %d differ" % (len(files1), len(mismatch) + len(errors)))
    pkg = os.path.join(out1, "fleetrain")
    py_files = [f for f in files1 if f != disguise.MAP_FILE_NAME]
    not_py = [f for f in py_files if not f.endswith(".py") or "__pycache__" in f or not f.startswith("fleetrain/")]
    src_files = disguise.list_package_files(src)
    report("a2", not not_py and len(py_files) == len(src_files) and
           not any(f.endswith("git_version_info_installed.py") for f in py_files),
           "ships only .py files under fleetrain/: %d files (source has %d .py without the skipped one)" %
           (len(py_files), len(src_files)))

    # ---- b: parse + leaks ------------------------------------------------------------------
    bad_parse, leaking = [], []
    for f in py_files:
        text = read(os.path.join(out1, f))
        try:
            ast.parse(text)
        except SyntaxError as e:
            bad_parse.append("%s: %s" % (f, e))
        leaks = disguise.find_leaks(text) + disguise.find_leaks(f)
        if leaks:
            leaking.append("%s: %s" % (f, leaks))
    map_leaks_new = []
    data = json.load(open(os.path.join(out1, disguise.MAP_FILE_NAME), encoding="utf-8"))
    for old, new in data["tokens"]:
        if disguise.find_leaks(new):
            map_leaks_new.append(new)
    report("b", not bad_parse and not leaking and not map_leaks_new,
           "ast.parse ok for %d/%d files; files with leaks: %d %s" %
           (len(py_files) - len(bad_parse), len(py_files), len(leaking), (bad_parse + leaking)[:3] or ""))
    probe = "x = deepspeed.ZeRO; ipg_buffer; ds_config; see github.com/a arXiv 0.14.2 #5545"
    report("b2", set(disguise.find_leaks(probe)) >= {"deepspeed", "ZeRO", "ipg_", "ipg", "ds_", "github.com", "arxiv",
                                                    "0.14.2", "5545"} and disguise.find_leaks("zero_grad zeros") == [],
           "find_leaks finds the planted strings: %s" % disguise.find_leaks(probe))

    # ---- c: injective, no pre-existing new token ------------------------------------------
    tok_re = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*")
    original = set()
    name_tokens_of_allowlist = []
    quoted_allowlist = []
    allow = set(disguise.COLLISION_ALLOWLIST)
    for rel in src_files:
        text = read(os.path.join(src, rel))
        original.update(tok_re.findall(text))
        original.update(tok_re.findall(rel.replace("/", " ")))
        if any(w in text for w in allow):
            for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                if tok.type == tokenize.NAME and tok.string in allow:
                    name_tokens_of_allowlist.append("%s:%d" % (rel, tok.start[0]))
            if re.search(r"(['\"])(?:%s)\1" % "|".join(allow), text):
                quoted_allowlist.append(rel)
    olds = [o for o, _ in data["tokens"]]
    news = [n for _, n in data["tokens"]]
    news_all = news + [r["replacement"] for r in data["context_rules"]]
    dup_new = sorted(set(n for n in news if news.count(n) > 1)) if len(set(news)) != len(news) else []
    pre_existing = sorted(set(n for n in news_all if n in original))
    unexpected = [n for n in pre_existing if n not in allow]
    not_in_pkg = [o for o in olds if o not in original]
    rmap = disguise.load_map(os.path.join(out1, disguise.MAP_FILE_NAME))
    full_image = {}
    for t in sorted(original):
        full_image.setdefault(rmap.rename_token(t), []).append(t)
    merged = {n: ts for n, ts in full_image.items() if len(ts) > 1}
    merged_unexpected = {n: ts for n, ts in merged.items() if n not in allow}
    report("c", len(set(olds)) == len(olds) and not dup_new and not unexpected and not not_in_pkg,
           "%d token renames, injective (%d distinct new names); new names that existed in the original package: %s" %
           (len(olds), len(set(news)), pre_existing))
    report("c2", not name_tokens_of_allowlist and not quoted_allowlist and not merged_unexpected,
           "allowlisted words %s: in the original they are a Python NAME token %d times and a whole string literal "
           "in %d files (prose only); merges over all %d original tokens: %s" %
           (sorted(allow), len(name_tokens_of_allowlist), len(quoted_allowlist), len(original), merged))
    zero_tokens = sorted(t for t in original if "zero" in t.lower())
    decided = dict(data["zero_token_decisions"])
    report("c3", set(zero_tokens) == set(decided),
           "zero table covers all %d tokens that contain 'zero' (feature %d, keep %d, context %d, explicit %d)" %
           (len(zero_tokens), sum(1 for d in decided.values() if d == disguise.FEATURE),
            sum(1 for d in decided.values() if d == disguise.KEEP),
            sum(1 for d in decided.values() if d == disguise.CONTEXT),
            sum(1 for d in decided.values() if d not in (disguise.FEATURE, disguise.KEEP, disguise.CONTEXT))))

    # ---- d: import in a fresh process -----------------------------------------------------
    env = child_env(work)
    opt_module_new = disguise.apply_text(OPT_MODULE_OLD, rmap)
    code = ("import sys; sys.path.insert(0, %r); import fleetrain; import importlib; "
            "m = importlib.import_module(%r); "
            "assert 'deepspeed' not in sys.modules, 'original package was imported'; "
            "assert not any(k.split('.')[0] == 'deepspeed' for k in sys.modules); "
            "assert fleetrain.__file__.startswith(%r), fleetrain.__file__; "
            "print('IMPORT_OK', m.__name__, hasattr(m, 'FleetrainShardOptimizer'), fleetrain.__version__, "
            "len([k for k in sys.modules if k.startswith('fleetrain')]))") % (out1, opt_module_new, out1)
    pd = subprocess.run([sys.executable, "-B", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        universal_newlines=True, env=env, cwd=work, timeout=120)
    line = [l for l in pd.stdout.splitlines() if l.startswith("IMPORT_OK")]
    report("d", pd.returncode == 0 and bool(line) and " True " in line[0],
           line[0] if line else "import failed: %s" % pd.stdout.strip()[-1500:])

    # ---- e: functional smoke test, renamed vs original ------------------------------------
    smoke_old = os.path.join(work, "smoke_original.py")
    smoke_new = os.path.join(work, "smoke_renamed.py")
    new_script = disguise.apply_text(SMOKE_TEMPLATE, rmap)
    with open(smoke_old, "w", encoding="utf-8") as f:
        f.write(SMOKE_TEMPLATE)
    with open(smoke_new, "w", encoding="utf-8") as f:
        f.write(new_script)
    script_leaks = disguise.find_leaks(new_script)
    procs = [
        subprocess.Popen([sys.executable, "-B", smoke_new, out1], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True, env=env, cwd=work),
        subprocess.Popen([sys.executable, "-B", smoke_old, ""], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True, env=env, cwd=work),
    ]
    outs = []
    for p in procs:
        try:
            o, _ = p.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            p.kill()
            o, _ = p.communicate()
            o += "\nTIMEOUT"
        outs.append(o)
    with open(os.path.join(work, "smoke_renamed.log"), "w", encoding="utf-8") as f:
        f.write(outs[0])
    with open(os.path.join(work, "smoke_original.log"), "w", encoding="utf-8") as f:
        f.write(outs[1])
    res_new, res_old = parse_result(outs[0]), parse_result(outs[1])
    if res_new is None:
        report("e", False, "renamed package did not finish the smoke run: %s" % outs[0].strip()[-2500:])
    else:
        ok_new = (procs[0].returncode == 0 and res_new["roots"] == ["fleetrain"]
                  and res_new["optimizer_class"] == "FleetrainShardOptimizer"
                  and res_new["optimizer_module"] == opt_module_new and all(res_new["changed"])
                  and res_new["counts"][0] > 0 and set(res_new["n_buffers"]) == {2} and not script_leaks)
        report("e", ok_new,
               "renamed engine+optimizer, CPU, 1 rank, stage 2, async_grad_sync=True, 2 steps: class %s in %s, "
               "losses %s, all params changed %s, calls [sync_flat_grads, flush_grad_queue, push_grad_to_queue] = %s, "
               "buffer slots used %s of %s buffers, leaks in the renamed script %s" %
               (res_new["optimizer_class"], res_new["optimizer_module"], res_new["losses"], all(res_new["changed"]),
                res_new["counts"], sorted(set(res_new["slots"])), sorted(set(res_new["n_buffers"])), script_leaks))
        log_leaks = disguise.find_leaks(outs[0])
        report("e2", not log_leaks, "log printed by the renamed package has no forbidden string: %s" % log_leaks)
        if res_old is None:
            report("e3", False, "original library did not finish the reference run: %s" % outs[1].strip()[-1500:])
        else:
            same = all(res_new[k] == res_old[k] for k in ("losses", "checksum", "changed", "counts", "slots", "n_buffers"))
            report("e3", same and res_old["roots"] == ["deepspeed"],
                   "same run with the original library gives identical losses/checksum/call counts: %s "
                   "(original losses %s, checksum %r vs %r)" %
                   (same, res_old["losses"], res_old["checksum"], res_new["checksum"]))
            relog = disguise.apply_text(outs[1], rmap)
            report("e4", not disguise.find_leaks(relog),
                   "apply_text on the log of the original run leaves no forbidden string: %s" %
                   disguise.find_leaks(relog))

    # ---- f: sample -------------------------------------------------------------------------
    sample_new = disguise.apply_text(SAMPLE, rmap)
    path_new = disguise.apply_path(OPT_PATH_OLD, rmap)
    report("f", disguise.find_leaks(sample_new) == [] and path_new == OPT_PATH_NEW
           and os.path.isfile(os.path.join(out1, OPT_PATH_NEW)),
           "apply_path -> %s; apply_text -> %s" % (path_new, sample_new))

    # ---- g: extras -------------------------------------------------------------------------
    built = disguise.build_map(src)
    paths = dict(built.paths)
    bad_lines, bad_struct, not_idem, differs_from_loaded = [], [], [], []
    for rel in src_files:
        old_text = read(os.path.join(src, rel))
        new_rel = paths[disguise.OLD_PKG + "/" + rel]
        new_text = read(os.path.join(out1, new_rel))
        if old_text.count("\n") != new_text.count("\n"):
            bad_lines.append(rel)
        if code_structure(old_text) != code_structure(new_text):
            bad_struct.append(rel)
        if disguise.apply_text(new_text, rmap) != new_text:
            not_idem.append(rel)
        if disguise.disguise_source(old_text, built) != new_text:
            differs_from_loaded.append(rel)
    report("g1", not bad_lines and not bad_struct,
           "all %d files keep their line count and their Python token structure (type, rows, operators, "
           "numbers): line mismatches %d, structure mismatches %d %s" %
           (len(src_files), len(bad_lines), len(bad_struct), bad_struct[:3] or ""))
    report("g2", not not_idem and disguise.apply_text(sample_new, rmap) == sample_new
           and disguise.apply_path(path_new, rmap) == path_new,
           "apply_text / apply_path are idempotent on all output files and on the sample: %d files change" %
           len(not_idem))
    report("g3", not differs_from_loaded and json.dumps(built.to_json()["tokens"]) == json.dumps(data["tokens"]),
           "build_map() in this process reproduces the written tree and rename_map.json")

    mods = [OPT_MODULE_OLD, "deepspeed.runtime.zero.config", "deepspeed.runtime.zero"]
    mods_file = os.path.join(work, "modules.json")
    with open(mods_file, "w", encoding="utf-8") as f:
        json.dump(mods, f)
    out3 = os.path.join(work, "out3")
    p3 = run_tool(src, out3, mods_file)
    expect = sorted(["fleetrain/__init__.py", "fleetrain/runtime/__init__.py", "fleetrain/runtime/shard/__init__.py",
                     "fleetrain/runtime/shard/config.py", OPT_PATH_NEW, disguise.MAP_FILE_NAME])
    got = tree_files(out3) if p3.returncode == 0 else []
    same_content = bool(got) and all(
        read(os.path.join(out3, f)) == read(os.path.join(out1, f)) for f in got if f != disguise.MAP_FILE_NAME)
    map3 = json.load(open(os.path.join(out3, disguise.MAP_FILE_NAME), encoding="utf-8")) if got else {}
    report("g4", got == expect and same_content and map3.get("tokens") == data["tokens"],
           "--modules ships exactly %s; files and token table equal to the full run: %s" % (got, same_content))
    notice = disguise.upstream_notice()
    report("g5", "DeepSpeed" in notice and "Apache License" in notice and "renaming tool" in notice
           and "copyright" in notice.lower(), "upstream_notice() names the origin, the licence and the renaming")


if __name__ == "__main__":
    sys.exit(main())
