#!/usr/bin/env bash
# Download public acoustic assets for the next BRIR-based data protocol.
# HUTUBS is used for the initial reproducible slice because every selected
# measured SOFA file is served by a stable public URL. SONICOM remains an
# optional later replacement once its transfer-service downloader is available.
set -euo pipefail

ROOT="/datasets/voxceleb2_exchange_datasets/spatial_assets"
HRTF_DIR="${ROOT}/hrtf_hutubs_measured"
TOOLS_DIR="${ROOT}/sofamyroom"
BRIR_DIR="${ROOT}/brir_adream"

mkdir -p "${HRTF_DIR}" "${BRIR_DIR}" "${ROOT}/manifests"

if [[ ! -d "${TOOLS_DIR}/.git" ]]; then
    git clone --depth 1 https://github.com/spatialaudiotools/sofamyroom.git "${TOOLS_DIR}"
fi

# Fixed, disjoint listener-HRTF split. No subject appears in more than one split.
declare -a TRAIN=(pp1 pp2 pp3 pp4 pp5 pp6 pp7 pp8 pp9 pp10 pp11 pp12 pp13 pp14 pp15 pp16)
declare -a VAL=(pp30 pp31 pp32 pp33)
declare -a TEST=(pp34 pp35 pp49 pp50)

download_subject() {
    local subject="$1" split="$2"
    local name="${subject}_HRIRs_measured.sofa"
    local out_dir="${HRTF_DIR}/${split}"
    mkdir -p "${out_dir}"
    # Public HUTUBS measured files are about 1.6 MB. Avoid re-fetching a
    # complete file if this script is restarted after a later large download.
    if [[ -f "${out_dir}/${name}" ]] && [[ $(stat -c%s "${out_dir}/${name}") -ge 1000000 ]]; then
        return
    fi
    curl --fail --location --retry 5 --retry-all-errors --retry-delay 5 --continue-at - \
        --output "${out_dir}/${name}" \
        "https://sofacoustics.org/data/database/hutubs/${name}"
}

for s in "${TRAIN[@]}"; do download_subject "${s}" train; done
for s in "${VAL[@]}"; do download_subject "${s}" val; done
for s in "${TEST[@]}"; do download_subject "${s}" test; done

# Measured apartment-like BRIRs, SOFA format, CC-BY-4.0. This archive is only
# for a held-out real-room evaluation; it is never used to train the simulator.
# Zenodo can close long transfer connections on this host. Resume the partial
# archive until curl reports a complete transfer; every retry uses HTTP Range.
until curl --fail --location --retry 5 --retry-all-errors --retry-delay 10 --continue-at - \
    --output "${BRIR_DIR}/BRIRs.zip" \
    "https://zenodo.org/records/49357/files/BRIRs.zip?download=1"; do
    sleep 15
done

{
    printf 'asset\tsplit\turl\n'
    for s in "${TRAIN[@]}"; do printf 'HUTUBS/%s_HRIRs_measured.sofa\ttrain\thttps://sofacoustics.org/data/database/hutubs/%s_HRIRs_measured.sofa\n' "$s" "$s"; done
    for s in "${VAL[@]}"; do printf 'HUTUBS/%s_HRIRs_measured.sofa\tval\thttps://sofacoustics.org/data/database/hutubs/%s_HRIRs_measured.sofa\n' "$s" "$s"; done
    for s in "${TEST[@]}"; do printf 'HUTUBS/%s_HRIRs_measured.sofa\ttest\thttps://sofacoustics.org/data/database/hutubs/%s_HRIRs_measured.sofa\n' "$s" "$s"; done
    printf 'ADREAM/BRIRs.zip\theldout-real-room\thttps://zenodo.org/records/49357/files/BRIRs.zip?download=1\n'
    printf 'SofaMyRoom\ttool\thttps://github.com/spatialaudiotools/sofamyroom\n'
} > "${ROOT}/manifests/sources.tsv"

find "${HRTF_DIR}" -type f -name '*.sofa' -print0 | sort -z | xargs -0 sha256sum > "${ROOT}/manifests/hutubs_sha256.txt"
sha256sum "${BRIR_DIR}/BRIRs.zip" > "${ROOT}/manifests/adream_sha256.txt"
