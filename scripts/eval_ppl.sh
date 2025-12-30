#!/bin/bash
CALIB_DATA=wikitext2  
BIT=4                 

cmd_base="--wbits ${BIT} --abits ${BIT} --a_sym --w_sym"
cmd_group="--act_group_size 16 --weight_group_size 16 "
cmd_reorder="--reorder --act_sort_metric abs_mean"
cmd_clip="--a_clip_ratio 1.0 --w_clip_ratio 1.0"
cmd_adv="--kv_cache"
cmd_eval="--eval_ppl"

MODELS=(
    # //path to your model.
    # "/home/esoc/models/Llama2-7B"
    # "/home/esoc/models/Llama-3-8B"
    "facebook/opt-6.7b"
)

# output results
dir=$(pwd)
resultFile="${dir}/ppl.csv"
if [ ! -f "${resultFile}" ]; then
echo "model,bit,wiki2" > "${resultFile}" 
fi
# run all models
for MODEL in "${MODELS[@]}"; do
    model_name=$(basename "${MODEL}")
    logFile="${dir}/atom_${model_name}_w${BIT}a${BIT}.log"

    echo "Processing model: ${model_name}"
    echo "Log file: ${logFile}"

    export CUDA_VISIBLE_DEVICES=0  
    python "${dir}/src/main.py" "${MODEL}" "${CALIB_DATA}" \
        ${cmd_base} ${cmd_group} ${cmd_reorder} ${cmd_clip} ${cmd_adv} ${cmd_eval} \
        2>&1 | tee "${logFile}"

    wiki2_ppl=$(grep ",wikitext2," "${logFile}" | awk -F ',' '{print $3}')

    echo "${model_name},${BIT},${wiki2_ppl}" >> "${resultFile}"
    echo "Result: ${model_name}, ${BIT}-bit, Wiki2 PPL = ${wiki2_ppl}"

done

echo "All done! Results saved to ${resultFile}"