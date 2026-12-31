#!/bin/bash
set -euo pipefail
cd "$WORK/bioaudit-safe"
J_CACHE=1291354
J_D101=$(sbatch --dependency=afterok:$J_CACHE slurm_icml/run_vista_round10_dev_s101.sbatch | awk "/Submitted batch job/{print \$4}")
echo "DEV_S101_JOB=$J_D101 (afterok:$J_CACHE)"
J_D102=$(sbatch --dependency=afterok:$J_CACHE slurm_icml/run_vista_round10_dev_s102.sbatch | awk "/Submitted batch job/{print \$4}")
echo "DEV_S102_JOB=$J_D102 (afterok:$J_CACHE)"
J_GATE=$(sbatch --dependency=afterok:$J_D101:$J_D102 slurm_icml/run_vista_round10_gate.sbatch | awk "/Submitted batch job/{print \$4}")
echo "GATE_JOB=$J_GATE (afterok:$J_D101:$J_D102)"
J_S42=$(sbatch --dependency=afterok:$J_GATE slurm_icml/run_vista_round10_test_650M_seed42.sbatch | awk "/Submitted batch job/{print \$4}")
echo "TEST_S42_JOB=$J_S42 (afterok:$J_GATE)"
J_S43=$(sbatch --dependency=afterok:$J_GATE slurm_icml/run_vista_round10_test_650M_seed43.sbatch | awk "/Submitted batch job/{print \$4}")
echo "TEST_S43_JOB=$J_S43 (afterok:$J_GATE)"
J_S44=$(sbatch --dependency=afterok:$J_GATE slurm_icml/run_vista_round10_test_650M_seed44.sbatch | awk "/Submitted batch job/{print \$4}")
echo "TEST_S44_JOB=$J_S44 (afterok:$J_GATE)"
