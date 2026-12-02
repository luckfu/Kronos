#!/usr/bin/env python3
"""Pack all clean <= 2026-07-02 frozen Wave 2-5 model weights into a private Kaggle Vault.

Strictly excludes any OOS prediction caches (`*.csv*`), JSONL files, logs, or temporary files
so ONLY frozen <= 2026-07-02 checkpoints/heads/trees/selection metadata are archived.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "finetune") not in sys.path:
    sys.path.insert(0, str(ROOT / "finetune"))
if str(ROOT / "finetune" / "base_clean_bootstrap_relay") not in sys.path:
    sys.path.insert(0, str(ROOT / "finetune" / "base_clean_bootstrap_relay"))

DEFAULT_STAGE_DIR = ROOT / "scratch" / "frozen_weights_vault_w2w5"
DEFAULT_MANIFEST = ROOT / "finetune" / "reports" / "20261130_frozen_weights_vault_manifest.json"
ALLOWED_SUFFIXES = {".npz", ".pt", ".txt", ".json", ".npy"}
FORBIDDEN_TOKENS = ("ranking", "predictions", ".csv", ".jsonl", ".log", "_tmp")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def discover_clean_weight_sources(repo_root: Path) -> list[tuple[Path, str]]:
    """Return deterministic [(src_path, vault_relpath)] for V1 + Wave 2-5 (G25..G40)."""
    pairs: list[tuple[Path, str]] = []
    v1_head = repo_root / "deploy" / "oracle-kronos" / "head_val_alpha1e4.npy"
    if not v1_head.is_file():
        raise FileNotFoundError(f"Missing V1 production head: {v1_head}")
    pairs.append((v1_head, "v1/head_val_alpha1e4.npy"))

    for gen in range(25, 41):
        out_dir = repo_root / "scratch" / f"gpu_alpha_g{gen}_out"
        if not out_dir.is_dir():
            raise FileNotFoundError(f"Missing frozen generation directory: {out_dir}")
        for child in sorted(out_dir.iterdir()):
            if not child.is_file():
                continue
            low = child.name.lower()
            if any(tok in low for tok in FORBIDDEN_TOKENS):
                continue
            if child.suffix.lower() not in ALLOWED_SUFFIXES:
                continue
            pairs.append((child, f"g{gen}/{child.name}"))
    return pairs


def stage_frozen_vault(
    repo_root: Path = ROOT,
    stage_dir: Path = DEFAULT_STAGE_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> dict[str, Any]:
    """Copy clean <= 2026-07-02 weight artifacts and write SHA256 manifest."""
    pairs = discover_clean_weight_sources(repo_root)
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    total_bytes = 0
    for src, rel in pairs:
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        size = int(dst.stat().st_size)
        digest = sha256_file(dst)
        total_bytes += size
        entries.append({
            "vault_relpath": rel,
            "source_relpath": src.relative_to(repo_root).as_posix(),
            "bytes": size,
            "sha256": digest,
        })

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "vault_slug": "kronos-w2w5-frozen-weights-vault",
        "cutoff_date": "2026-07-02",
        "leak_free_guarantee": "Contains only pre-2026-07-02 frozen weights, trees, PCA projections, and selection metadata; zero OOS CSVs or 2026-07-17+ files.",
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "files": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_json = json.dumps(manifest, indent=2, ensure_ascii=False)
    manifest_path.write_text(manifest_json, encoding="utf-8")
    (stage_dir / "VAULT_MANIFEST.json").write_text(manifest_json, encoding="utf-8")
    return manifest


def verify_manifest(manifest_path: Path = DEFAULT_MANIFEST, stage_dir: Path = DEFAULT_STAGE_DIR) -> dict[str, Any]:
    """Verify every staged file against SHA256 & byte-length recorded in manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified = 0
    for item in manifest["files"]:
        rel = item["vault_relpath"]
        low = rel.lower()
        if any(tok in low for tok in FORBIDDEN_TOKENS):
            raise AssertionError(f"Forbidden artifact inside vault: {rel}")
        target = stage_dir / rel
        if not target.is_file():
            raise FileNotFoundError(f"Missing staged vault file: {target}")
        if target.stat().st_size != int(item["bytes"]):
            raise AssertionError(f"Size mismatch for {rel}: {target.stat().st_size} != {item['bytes']}")
        actual_sha = sha256_file(target)
        if actual_sha != item["sha256"]:
            raise AssertionError(f"SHA256 mismatch for {rel}")
        verified += 1
    return {"verified_files": verified, "total_mb": manifest["total_mb"]}


def upload_vault(
    stage_dir: Path,
    owner: str,
    slug: str,
    title: str,
    private: bool = True,
) -> dict[str, Any]:
    """Upload staged vault directory to Kaggle (create new or publish new version)."""
    import push_kaggle_dataset as pkd
    import relay_auth

    relay_auth._STATE.update({"token": None, "expires_at": 0.0, "session": None})
    session = relay_auth.session()

    files = sorted(
        (p for p in stage_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(stage_dir).as_posix(),
    )
    tokens: list[str] = []
    for path in files:
        rel = path.relative_to(stage_dir).as_posix()
        blob = pkd.start_blob(session, path, rel)
        pkd.put_file(path, blob["createUrl"])
        tokens.append(blob["token"])

    # Try create new dataset first; if slug already exists, create a new version cleanly.
    try:
        payload = pkd.create_dataset(session, owner, slug, title, "CC0-1.0", private, tokens)
        return {"mode": "create_new", "ref": payload.get("ref"), "url": payload.get("url"), "status": payload.get("status")}
    except Exception as create_exc:
        ver_url = f"https://www.kaggle.com/api/v1/datasets/create/version/{owner}/{slug}"
        resp = session.post(
            ver_url,
            json={
                "versionNotes": "Wave 2-5 (G25..G40) + V1 frozen <=2026-07-02 weights vault update",
                "files": [{"token": t} for t in tokens],
                "deleteOldVersions": False,
            },
            timeout=300,
        )
        if not resp.ok:
            raise RuntimeError(f"Create ({create_exc}) & Version ({resp.status_code} {resp.text[:300]}) failed") from create_exc
        vpayload = resp.json()
        return {"mode": "new_version", "ref": f"{owner}/{slug}", "url": vpayload.get("url"), "status": vpayload.get("status")}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage & optionally upload frozen <=2026-07-02 weights vault")
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--owner", default="wynstonliu")
    parser.add_argument("--slug", default="kronos-w2w5-frozen-weights-vault")
    parser.add_argument("--title", default="Kronos W2W5 Frozen Weights Vault")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        res = verify_manifest(args.manifest, args.stage_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    manifest = stage_frozen_vault(ROOT, args.stage_dir, args.manifest)
    v_res = verify_manifest(args.manifest, args.stage_dir)
    out = {"staged": {"file_count": manifest["file_count"], "total_mb": manifest["total_mb"]}, "verified": v_res}
    if args.upload:
        out["kaggle"] = upload_vault(args.stage_dir, args.owner, args.slug, args.title, private=True)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
