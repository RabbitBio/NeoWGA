#!/usr/bin/env python3
"""
Downloads 8 representative full avian RefSeq whole genomes (.fna.gz) from NCBI FTP in parallel,
links the 2 local Galliformes assemblies (galGal6.fa.gz, melGal5.fa.gz), verifies gzip integrity,
writes `birds10_manifest.json`, and checks/fetches Progressive Cactus binary release for head-to-head benchmarking.
"""

import concurrent.futures
import json
import os
import re
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA10 = os.path.join(ROOT, "data", "birds10")
TP_DIR = os.path.join(ROOT, "third_party")

SPECIES_10 = [
    {
        "name": "galGal6",
        "scientific": "Gallus gallus",
        "common": "Chicken",
        "order": "Galliformes",
        "clade": "Galliformes",
        "is_draft": False,
        "local_gz": "/home/user_home/yzk/workspace/fastga-gpu-birds/data/galGal6.fa.gz",
    },
    {
        "name": "melGal5",
        "scientific": "Meleagris gallopavo",
        "common": "Wild Turkey",
        "order": "Galliformes",
        "clade": "Galliformes",
        "is_draft": True,
        "local_gz": "/home/user_home/yzk/workspace/fastga-gpu-birds/data/melGal5.fa.gz",
    },
    {
        "name": "anaPla",
        "scientific": "Anas platyrhynchos",
        "common": "Mallard Duck (T2T)",
        "order": "Anseriformes",
        "clade": "Anseriformes",
        "is_draft": False,
        "ncbi_sp": "Anas_platyrhynchos",
        "acc": "GCF_047663525.1_IASCAAS_PekinDuck_T2T",
    },
    {
        "name": "strCam",
        "scientific": "Struthio camelus",
        "common": "Ostrich",
        "order": "Struthioniformes",
        "clade": "Palaeognathae",
        "is_draft": False,
        "ncbi_sp": "Struthio_camelus",
        "acc": "GCF_040807025.1_bStrCam1.hap1",
    },
    {
        "name": "colLiv",
        "scientific": "Columba livia",
        "common": "Rock Pigeon",
        "order": "Columbiformes",
        "clade": "Columbaves",
        "is_draft": False,
        "ncbi_sp": "Columba_livia",
        "acc": "GCF_036013475.1_bColLiv1.pat.W.v2",
    },
    {
        "name": "calAnn",
        "scientific": "Calypte anna",
        "common": "Anna's Hummingbird",
        "order": "Apodiformes",
        "clade": "Strisores",
        "is_draft": False,
        "ncbi_sp": "Calypte_anna",
        "acc": "GCF_003957555.1_bCalAnn1_v1.p",
    },
    {
        "name": "aquChr",
        "scientific": "Aquila chrysaetos",
        "common": "Golden Eagle",
        "order": "Accipitriformes",
        "clade": "Accipitrimorphae",
        "is_draft": False,
        "ncbi_sp": "Aquila_chrysaetos",
        "acc": "GCF_900496995.4_bAquChr1.4",
    },
    {
        "name": "falPer",
        "scientific": "Falco peregrinus",
        "common": "Peregrine Falcon",
        "order": "Falconiformes",
        "clade": "Falconiformes",
        "is_draft": False,
        "ncbi_sp": "Falco_peregrinus",
        "acc": "GCF_023634155.1_bFalPer1.pri",
    },
    {
        "name": "taeGut",
        "scientific": "Taeniopygia guttata",
        "common": "Zebra Finch (T2T/v7)",
        "order": "Passeriformes",
        "clade": "Passeriformes",
        "is_draft": False,
        "ncbi_sp": "Taeniopygia_guttata",
        "acc": "GCF_048771995.1_bTaeGut7.mat",
    },
    {
        "name": "geoFor",
        "scientific": "Geospiza fortis",
        "common": "Darwin's Medium Ground Finch",
        "order": "Passeriformes",
        "clade": "Passeriformes",
        "is_draft": True,
        "ncbi_sp": "Geospiza_fortis",
        "acc": "GCF_000277835.1_GeoFor_1.0",
    },
]


def fetch_one(sp):
    nm = sp["name"]
    dst = os.path.join(DATA10, f"{nm}.fa.gz")
    if "local_gz" in sp:
        if not os.path.exists(dst):
            os.symlink(sp["local_gz"], dst)
        sz_mb = round(os.path.getsize(dst) / 1e6, 2)
        print(f"[OK symlink] {nm}: {sz_mb} MB")
        return dst, sz_mb

    if os.path.exists(dst) and os.path.getsize(dst) > 100_000_000:
        rc = subprocess.run(["gzip", "-t", dst]).returncode
        if rc == 0:
            sz_mb = round(os.path.getsize(dst) / 1e6, 2)
            print(f"[OK cached] {nm}: {sz_mb} MB")
            return dst, sz_mb

    acc = sp["acc"]
    ncbi_sp = sp["ncbi_sp"]
    url = f"https://ftp.ncbi.nlm.nih.gov/genomes/refseq/vertebrate_other/{ncbi_sp}/latest_assembly_versions/{acc}/{acc}_genomic.fna.gz"
    print(f"[Downloading] {nm} <- {url}")
    subprocess.run(
        ["curl", "-sS", "-fL", "--retry", "5", "--retry-delay", "3", "-C", "-", "-o", dst, url],
        check=True,
    )
    subprocess.run(["gzip", "-t", dst], check=True)
    sz_mb = round(os.path.getsize(dst) / 1e6, 2)
    print(f"[Done] {nm}: {sz_mb} MB verified!")
    return dst, sz_mb


def check_docker_and_cactus():
    os.makedirs(TP_DIR, exist_ok=True)
    try:
        out = subprocess.check_output(["docker", "info"], text=True, stderr=subprocess.DEVNULL)
        for ln in out.splitlines():
            if "Docker Root Dir" in ln:
                droot = ln.split(":", 1)[1].strip()
                df_out = subprocess.check_output(["df", "-h", droot], text=True)
                print(f"[Docker] Root={droot}\n{df_out.strip()}")
    except Exception as e:
        print("[Docker check]", e)

    # Check Cactus release HTML page (no REST API rate limit)
    try:
        html = urllib.request.urlopen(
            "https://github.com/ComparativeGenomicsToolkit/cactus/releases/expanded_assets/v2.9.3",
            timeout=15,
        ).read().decode()
        bins = re.findall(r'href="([^"]*cactus-bin[^"]*\.tar\.gz)"', html)
        print("[Cactus v2.9.3 binary tarballs]:", bins)
    except Exception as e:
        print("[Cactus v2.9.3 check]", e)


def main():
    os.makedirs(DATA10, exist_ok=True)
    check_docker_and_cactus()

    manifest = {"species": [], "newick_tree": "((strCam:0.19,((galGal6:0.055,melGal5:0.055):0.065,anaPla:0.12):0.05):0.02,(colLiv:0.13,(calAnn:0.15,(aquChr:0.11,(falPer:0.11,(taeGut:0.045,geoFor:0.045):0.085):0.02):0.02):0.01):0.02);"}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {ex.submit(fetch_one, sp): sp for sp in SPECIES_10}
        results = {}
        for fut in concurrent.futures.as_completed(fut_map):
            sp = fut_map[fut]
            dst, sz_mb = fut.result()
            results[sp["name"]] = (dst, sz_mb)

    for sp in SPECIES_10:
        dst, sz_mb = results[sp["name"]]
        entry = dict(sp)
        entry["fasta_gz"] = dst
        entry["gz_mb"] = sz_mb
        manifest["species"].append(entry)

    mf_path = os.path.join(DATA10, "birds10_manifest.json")
    with open(mf_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[All 10 Avian Whole Genomes Ready!] Manifest saved to {mf_path}")


if __name__ == "__main__":
    main()
