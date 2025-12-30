cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/hadoop-aipnlp/LA/hanzhuowen02/verl_1217_v3_step20_num5
LOG_DIR="log_1.5b_8k_v3_step20_num5"

if [ ! -d "$LOG_DIR" ]; then
    echo "Log directory '$LOG_DIR' does not exist. Creating..."
    mkdir -p "$LOG_DIR"
fi

nohup bash examples/grpo_trainer/run_distill_qwen_1.5b.sh > ${LOG_DIR}/1.5b.log02