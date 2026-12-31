"""Build appendix_b/data/pf00014.npz, the data of Theoretical Biophysics 2.4 (Potts models and DCA).

That lecture downloads the file from this repository, so keep it here.

Sources, both public:
  Pfam family PF00014 (Kunitz/BPTI domain), full alignment in Stockholm format, from InterPro:
      https://www.ebi.ac.uk/interpro/api/entry/pfam/PF00014/?annotation=alignment:full&download
  Crystal structure of bovine pancreatic trypsin inhibitor, PDB entry 5PTI:
      https://files.rcsb.org/download/5PTI.pdb
The file in the repository was built from downloads of 2026-12-30. A later Pfam release gives slightly different numbers.

What the script does:
  1. keeps the match columns of the alignment (the 53 positions of the Pfam model) and drops the insert columns,
  2. codes each sequence as integers, 0 for a gap and 1 to 20 for the amino acids in the order of ALPHABET,
  3. drops sequences with more than 20% gaps and exact duplicates,
  4. maps the 53 columns to the residues of 5PTI through the bovine sequence (BPT1_BOVIN) in the alignment,
  5. computes the smallest distance between heavy atoms for every pair of residues, and the C-alpha coordinates.

Usage:  python scripts/make_pf00014.py [--cache DIR]
With --cache, files already in DIR (pf00014_full.gz, 5pti.pdb) are used and not downloaded again.
"""
import argparse
import gzip
import pathlib
import urllib.request

import numpy as np

ALN_URL = "https://www.ebi.ac.uk/interpro/api/entry/pfam/PF00014/?annotation=alignment:full&download"
PDB_URL = "https://files.rcsb.org/download/5PTI.pdb"
ALPHABET = "-ACDEFGHIKLMNPQRSTVWY"
THREE = dict(ALA="A", CYS="C", ASP="D", GLU="E", PHE="F", GLY="G", HIS="H", ILE="I", LYS="K", LEU="L", MET="M",
             ASN="N", PRO="P", GLN="Q", ARG="R", SER="S", THR="T", VAL="V", TRP="W", TYR="Y")
OUT = pathlib.Path(__file__).resolve().parent.parent / "appendix_b" / "data" / "pf00014.npz"


def fetch(url, path):
    if not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "course-notes-build"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    return path


def read_alignment(path):
    names, rows = [], []
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.strip() and line[0] != "#" and not line.startswith("//"):
                name, seq = line.split()[:2]
                names.append(name)
                rows.append(seq)
    return names, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None)
    args = ap.parse_args()
    cache = pathlib.Path(args.cache) if args.cache else OUT.parent
    cache.mkdir(parents=True, exist_ok=True)
    names, rows = read_alignment(fetch(ALN_URL, cache / "pf00014_full.gz"))
    width = len(rows[0])
    print(f"{len(rows)} sequences, {width} alignment columns")

    # match columns hold upper-case letters and '-', insert columns hold lower-case letters and '.'
    insert_chars = np.frombuffer(b".abcdefghijklmnopqrstuvwxyz", dtype="S1")
    is_match = np.ones(width, bool)
    for seq in rows:
        is_match &= ~np.isin(np.frombuffer(seq.encode(), dtype="S1"), insert_chars)
    cols = np.where(is_match)[0]
    code = {a: i for i, a in enumerate(ALPHABET)}
    X = np.array([[code.get(seq[c], 0) for c in cols] for seq in rows], np.uint8)   # X, B, Z become gaps
    L = len(cols)
    print(f"{L} match columns")

    # the bovine sequence and the residue of 5PTI in each column
    k0 = next(k for k, n in enumerate(names) if n.startswith("BPT1_BOVIN"))
    bpti = X[k0].copy()
    atoms, resname = {}, {}
    for line in open(fetch(PDB_URL, cache / "5pti.pdb"), errors="replace"):
        if line.startswith("ATOM") and line[21] == "A" and line[16] in " A" and line[76:78].strip() not in ("H", "D"):
            r = int(line[22:26])
            atoms.setdefault(r, []).append((line[12:16].strip(), [float(line[30:38]), float(line[38:46]), float(line[46:54])]))
            resname[r] = THREE[line[17:20]]
    residues = sorted(atoms)
    pdbseq = "".join(resname[r] for r in residues)
    letters = "".join(ALPHABET[a] for a in bpti if a > 0)
    first = residues[pdbseq.find(letters)]                       # residue of 5PTI in the first column
    resnum, r = [], first
    for a in bpti:
        resnum.append(r if a > 0 else -1)
        r += a > 0
    resnum = np.array(resnum, np.int16)
    assert all(resname[r] == ALPHABET[a] for r, a in zip(resnum, bpti) if r > 0)
    print(f"columns map to residues {resnum[0]} to {resnum[resnum > 0][-1]} of 5PTI, "
          f"{int(np.sum(resnum < 0))} column without a residue")

    D = np.full((L, L), np.nan, np.float32)
    ca = np.full((L, 3), np.nan, np.float32)
    xyz = {r: np.array([c for _, c in atoms[r]]) for r in residues}
    for i in range(L):
        if resnum[i] < 0:
            continue
        ca[i] = next(c for n, c in atoms[resnum[i]] if n == "CA")
        for j in range(L):
            if resnum[j] > 0:
                D[i, j] = np.sqrt(((xyz[resnum[i]][:, None] - xyz[resnum[j]][None]) ** 2).sum(-1)).min()

    X = X[(X == 0).mean(1) <= 0.2]
    X = np.unique(X, axis=0)
    print(f"{len(X)} distinct sequences with at most 20% gaps")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, X=X, bpti=bpti, D=D, ca=ca, resnum=resnum, alphabet=np.array(ALPHABET))
    print(f"saved {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
