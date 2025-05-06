#!/bin/bash
CALIB_DATA=wikitext2
BIT=4

cmd_base="--wbits ${BIT} --abits ${BIT} --a_sym --w_sym"
cmd_group="--act_group_size 16 --weight_group_size 16 "
cmd_reorder="--reorder --act_sort_metric abs_mean --cache_index"
cmd_clip="--a_clip_ratio 1.0 --w_clip_ratio 1.0"
cmd_adv="--kv_cache"
cmd_eval="--eval_common_sense "

MODELS=(
    # //path to your model.
)

# output results
dir=$(pwd)
resultFile="${dir}/acc.csv"
if [ ! -f "${resultFile}" ]; then
    echo "model,bit,piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande" > "${resultFile}"
fi
# run all models
for MODEL in "${MODELS[@]}"; do

    model_name=$(basename "${MODEL}")
    logFile="${dir}/${model_name}_w${BIT}a${BIT}_zeroshot.log"

    echo "Processing model: ${model_name}"
    echo "Log file: ${logFile}"

    CUDA_VISIBLE_DEVICES=1  python "${dir}/../model/main.py" "${MODEL}" "${CALIB_DATA}" \
        ${cmd_base} ${cmd_group} ${cmd_reorder} ${cmd_clip} ${cmd_adv} ${cmd_eval} \
        2>&1 | tee "${logFile}"


    piqa=$(grep "INFO piqa :" "${logFile}" | awk -F ':' '{print $2}' | tr -d ' ')
    arc_easy=$(grep "INFO arc_easy :" "${logFile}" | awk -F ':' '{print $2}' | tr -d ' ')
    arc_challenge=$(grep "INFO arc_challenge :" "${logFile}" | awk -F ':' '{print $2}' | tr -d ' ')
    boolq=$(grep "INFO boolq :" "${logFile}" | awk -F ':' '{print $2}' | tr -d ' ')
    hellaswag=$(grep "INFO hellaswag :" "${logFile}" | awk -F ':' '{print $2}' | tr -d ' ')
    winogrande=$(grep "INFO winogrande :" "${logFile}" | awk -F ':' '{print $2}' | tr -d ' ')

    echo "${model_name},${BIT},${piqa},${arc_easy},${arc_challenge},${boolq},${hellaswag},${winogrande}" >> "${resultFile}"
    echo "Result for ${model_name}:"
    echo "piqa: ${piqa}, arc_easy: ${arc_easy}, arc_challenge: ${arc_challenge}, boolq: ${boolq}, hellaswag: ${hellaswag}, winogrande: ${winogrande}"
done

echo "All done! Results saved to ${resultFile}"