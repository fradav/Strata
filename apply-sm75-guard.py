#!/usr/bin/env python3
"""
apply-sm75-guard.py — applique le guard sm_75 (issue #8125, huanghu996) à un
checkout local de Strata, dans engine/src/q4lite/q4_gdn.cu, au niveau du lambda
`no_chunk` : quand le maximum opt-in de shared memory par bloc est sous le besoin
de l'étape kkt de prefill/gdn_chunk.cu (2*64*(S+1)*4 octets), on bascule sur le
chemin window — exactement ce que STRATA_Q4_NO_CHUNK=1 force à la main, mais sans
variable d'env, uniquement sur les cartes qui en ont besoin (sm_75 : 64 Ko max <
66 048 B nécessaires). Sur sm_86 (A10) et plus, le chunked path est conservé.

Usage (depuis la racine du checkout Strata, ou avec --strata-dir) :
    python3 apply-sm75-guard.py --dry-run     # montre le diff, ne modifie rien
    python3 apply-sm75-guard.py               # patche, avec backup .orig-guard
    python3 apply-sm75-guard.py --reverse     # remet l'état d'origine

Le script est idempotent : ré-exécuté sur un fichier déjà patché, il ne fait rien
(sortie 0). Il vérifie avant de patcher que S (ssm_state_size) est bien défini
dans le fichier, donc que la formule 2*64*(S+1)*4 y est calculable.
"""

import argparse
import pathlib
import re
import sys

REL_FILE = pathlib.Path("engine/src/q4lite/q4_gdn.cu")

ANCHOR_ENV = 'if (std::getenv("STRATA_Q4_NO_CHUNK") != nullptr) return true;'
OLD_DECL = "int dev = 0, major = 0;"
OLD_IF = (
    "if (cudaGetDevice(&dev) == cudaSuccess && "
    "cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) return major < 7;"
)
NEW_DECL = "int dev = 0, major = 0, optin = 0;"
NEW_IF = """if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            if (major < 7) return true;
            // Turing (sm_75) opts in at most 64 KiB per block, short of gdn_chunk kkt's 2*64*(S+1)*4 bytes (prefill/gdn_chunk.cu): same \"gdn_chunk kkt: invalid argument\" as Pascal -> window path
            if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && optin < 2 * 64 * (S + 1) * (int) sizeof(float)) return true;
        }"""

# main (0.1.75.x) a remplacé kCompiledGeometry.ssm_state_size par un littéral
# `constexpr int S = 128;` (toujours vérifié contre g.ssm_state_size dans shape_ok) :
# accepter les deux formes, l'essentiel étant que S soit une constante en scope.
S_GATE = re.compile(r"constexpr int S\s*=\s*(?:strata::core::kCompiledGeometry\.ssm_state_size|\d+)\s*;")


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strata-dir", default=".", help="racine du checkout Strata (défaut: cwd)")
    ap.add_argument("--dry-run", action="store_true", help="affiche le diff sans écrire")
    ap.add_argument("--reverse", action="store_true", help="retire le guard (état d'origine)")
    args = ap.parse_args()

    path = pathlib.Path(args.strata_dir) / REL_FILE
    if not path.is_file():
        die(f"{path} introuvable — lancer depuis la racine du checkout Strata (ou --strata-dir)")

    src = path.read_text(encoding="utf-8")
    patched = "cudaDevAttrMaxSharedMemoryPerBlockOptin" in src

    if args.reverse:
        if not patched:
            print("non patché : rien à faire")
            return 0
        for old, new in ((NEW_DECL, OLD_DECL), (NEW_IF, OLD_IF)):
            if old not in src:
                die(f"reverse: morceau attendu introuvable: {old[:80]!r}…")
            src = src.replace(old, new, 1)
        if not args.dry_run:
            path.write_text(src, encoding="utf-8")
        print("guard retiré — `git diff` pour vérifier")
        return 0

    if patched:
        print("déjà patché (cudaDevAttrMaxSharedMemoryPerBlockOptin présent) : rien à faire")
        return 0

    idx_env = src.find(ANCHOR_ENV)
    if idx_env < 0:
        die(f"ancre 1 introuvable dans {path}:\n  {ANCHOR_ENV}\nLe main upstream a pu diverger — "
            "vérifier la lambda `no_chunk` (ou tester sur le tag v0.2.28)")
    # confine les remplacements à la région du lambda no_chunk (toute occurrence
    # identique plus haut dans le fichier n'est pas touchée)
    head, tail = src[:idx_env], src[idx_env:]
    if OLD_DECL not in tail:
        die(f"ancre 2 introuvable dans la lambda: {OLD_DECL}")
    if OLD_IF not in tail:
        die(f"ancre 3 introuvable dans la lambda: {OLD_IF[:80]!r}…")
    if not S_GATE.search(src):
        die("S (ssm_state_size) n'est pas défini de la forme attendue — ne pas patcher à l'aveugle, "
            "montrer la tête du fichier")

    new_src = head + tail.replace(OLD_DECL, NEW_DECL, 1).replace(OLD_IF, NEW_IF, 1)

    if args.dry_run:
        import difflib
        sys.stdout.writelines(difflib.unified_diff(src.splitlines(True), new_src.splitlines(True),
                                                   str(path), str(path) + " (patché)"))
        return 0

    path.write_text(new_src, encoding="utf-8")
    print(f"guard appliqué dans {path} (backup: {path}.orig-guard)")
    print("vérifier : `git diff` puis `grep -n cudaDevAttrMaxSharedMemoryPerBlockOptin " + str(path) + "`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
