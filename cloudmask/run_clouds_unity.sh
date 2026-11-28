#!/usr/bin/env bash
#SBATCH --job-name=goes18-clouds
#SBATCH --partition=uri-cpu
#SBATCH --qos=long
#SBATCH --exclude=uri-cpu036
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=5-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=colton.super@uri.edu

set -Eeuo pipefail

# Submit this file from the directory containing clouds.py. Any of these values
# can be overridden on the sbatch command line; see the examples below.
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
CLOUDS_PY="${CLOUDS_PY:-/home/colton_super_uri_edu/goflow_pacific/cloudmask/clouds.py}"
START_DATE="${START_DATE:-2024-10-01}"
END_DATE="${END_DATE:-2024-11-01}"
BBOX="${BBOX:--5 15 190 250}"
OUTPUT_DIR="${OUTPUT_DIR:-/project/pi_nicholas_pizzo_uri_edu/colton_goflow/goes}"
WORKERS="${SLURM_CPUS_PER_TASK:-16}"
LIST_WORKERS="${LIST_WORKERS:-32}"
CLOUDS_ENV="${CLOUDS_ENV:-/home/colton_super_uri_edu/goflow/.venv}"

# By default, activate the existing goflow virtual environment.
# Set CLOUDS_ENV to a different virtual environment path if desired.
module purge
if [[ ! -f "${CLOUDS_ENV}/bin/activate" ]]; then
    echo "Python environment not found: ${CLOUDS_ENV}" >&2
    echo "Create it using the one-time setup commands in the accompanying instructions." >&2
    exit 1
fi
# shellcheck disable=SC1091
source "${CLOUDS_ENV}/bin/activate"

if [[ ! -f "${CLOUDS_PY}" ]]; then
    echo "Python program not found: ${CLOUDS_PY}" >&2
    echo "Copy the pasted code to clouds.py or set CLOUDS_PY to its full path." >&2
    exit 1
fi

read -r -a BBOX_VALUES <<< "${BBOX}"
if [[ "${#BBOX_VALUES[@]}" -ne 4 ]]; then
    echo "BBOX must contain: LAT_MIN LAT_MAX LON_MIN LON_MAX" >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"

if ! python -c 'import numpy, netCDF4, tqdm, s3fs, h5py, global_land_mask'; then
    echo "The Python environment is missing one or more required packages." >&2
    exit 1
fi

echo "Job:        ${SLURM_JOB_ID:-interactive}"
echo "Host:       $(hostname)"
echo "Python:     $(command -v python)"
echo "Program:    ${CLOUDS_PY}"
echo "Dates:      ${START_DATE} through ${END_DATE} (end date is exclusive)"
echo "BBOX:       ${BBOX}"
echo "Output:     ${OUTPUT_DIR}"
echo "Cadence:    10 minutes"
echo "Workers:    ${WORKERS}"
echo "List jobs:  ${LIST_WORKERS}"

srun --ntasks=1 --cpus-per-task="${WORKERS}" \
    python -u "${CLOUDS_PY}" \
        --start-date "${START_DATE}" \
        --end-date "${END_DATE}" \
        --bbox "${BBOX_VALUES[@]}" \
        --output-dir "${OUTPUT_DIR}" \
        --workers "${WORKERS}" \
        --list-workers "${LIST_WORKERS}"
