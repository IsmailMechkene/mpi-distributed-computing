"""Helpers shared by the benchmark scripts: run an MPI program and parse its timing output."""
import os
import re
import subprocess

RE_SEQ = re.compile(r"\[Time\] Sequential\s*:\s*([\d.]+)")
RE_COMP = re.compile(r"\[Time\] Parallel \(compute\)\s*:\s*([\d.]+)")
RE_COMM = re.compile(r"\[Time\] Communication\s*:\s*([\d.]+)")


def binary_path(bin_dir, name):
    """Absolute path of a compiled program, adding .exe on Windows."""
    if os.name == "nt":
        name += ".exe"
    return os.path.abspath(os.path.join(bin_dir, name))


def run_and_parse(cmd):
    """Run an MPI command and return (t_seq, t_comp, t_comm, speedup); zeros on failure."""
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        out = res.stdout
        t_seq = float(RE_SEQ.search(out).group(1))
        t_comp = float(RE_COMP.search(out).group(1))
        t_comm = float(RE_COMM.search(out).group(1))
        speedup = t_seq / t_comp if t_comp > 0 else 0.0
        return t_seq, t_comp, t_comm, speedup
    except Exception as e:
        print(f"Run failed ({' '.join(cmd)}): {e}")
        return 0.0, 0.0, 0.0, 0.0
