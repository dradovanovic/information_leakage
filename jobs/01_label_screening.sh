#!/bin/bash -l
# Label screening: which attributes can a teacher learn at all?
# MLP on 30-minute weeks, all weeks per household, 5 seeds per label (full pipeline incl. baselines).
#   sbatch jobs/01_label_screening.sh                       (CER)
#   sbatch --export=ALL,DATASET=at2018 jobs/01_label_screening.sh
#SBATCH --job-name=01_label_screening
#SBATCH --output=logs/01_label_screening/%x_%j.out
#SBATCH --error=logs/01_label_screening/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti
#SBATCH --time=12:00:00
source jobs/_common.sh 01_label_screening
DATASET="${DATASET:-cer2011}"
case "$DATASET" in
    cer2011) DEFAULT_LABELS="Single Family_Home Age_House Retired Employment_Status Unoccupied Income_Group Social_Class Age_Person Gender Home_Owned Floor_Area Number_Appliances Electric_Cooking Split_House Apartment" ;;
    at2011)  DEFAULT_LABELS="Single Family_Home Age_House Retired Employment_Status Unoccupied Income_Group Age_Person Gender Floor_Area Number_Appliances Apartment Heat_Pump" ;;
    at2018)  DEFAULT_LABELS="Single Family_Home Home_Owned Floor_Area Number_Appliances Split_House Apartment Heat_Pump Swimming_Pool Pv" ;;
esac
for label in ${LABELS:-$DEFAULT_LABELS}; do
    run_one "$DATASET" "$label" "mlp_30min" --arch mlp --resolution native --seeds "${SEEDS:-5}" \
        || echo "FAILED $DATASET $label"
done
python3 jobs/collect.py "$STAGE"
