#!/bin/bash
# 正式比較：4 組 × 5 個 seed，每次從頭練 10 萬步，練完馬上評估。
# 用法：bash scripts/skrl/run_compare.sh
# 中斷後重新執行同一行即可：已完成的會跳過，練到一半的那次從頭重練。
# 進度：cat logs/run/formal_status.txt
source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
cd "$(dirname "$0")/../.."

STEPS=${STEPS:-100000}
SEEDS=${SEEDS:-"1 2 3 4 5"}
GROUPS_=${GROUPS_:-"HybridLow HybridHigh PureRLLow PureRLHigh"}
PREFIX=${PREFIX:-F}
ENVS=${ENVS:-2048}
EVAL_STEPS=${EVAL_STEPS:-"25000 50000 75000 100000"}
ST=logs/run/formal_status.txt
mkdir -p logs/run logs/eval
log() { echo "$(date '+%m-%d %H:%M') $*" | tee -a $ST; }

# 規則 2：開跑後程式不能變，否則 20 次就不是同一個實驗
CODE="source scripts/skrl"
[ -z "$(git status --porcelain -- $CODE)" ] || [ -n "$ALLOW_DIRTY" ] || { log "程式有未 commit 的修改，停止"; exit 1; }
VERSION=$(git rev-parse HEAD:source HEAD:scripts/skrl | tr '\n' ' ')

# 以 seed 為外層：中途停下來時，四組完成的次數仍然一樣多
for seed in $SEEDS; do
  for group in $GROUPS_; do
    name=${PREFIX}_${group}_s$seed
    [ -f logs/eval/$name.json ] && continue
    [ "$(git rev-parse HEAD:source HEAD:scripts/skrl | tr '\n' ' ')" = "$VERSION" ] && { [ -z "$(git status --porcelain -- $CODE)" ] || [ -n "$ALLOW_DIRTY" ]; } || { log "程式被改動，停止"; exit 1; }
    log "$name 開始 commit $(git rev-parse --short HEAD)"
    python scripts/skrl/train.py --task SpiderCmp$group --headless --num_envs $ENVS --seed $seed --max_iterations $((STEPS / 16)) agent.agent.experiment.experiment_name=$name > logs/run/$name.log 2>&1
    code=$?
    log "$name 訓練結束 exit $code overflow $(grep -ac overflow logs/run/$name.log)"
    run=$(ls -dt logs/skrl/compare/*_ppo_torch_$name | head -1)
    timeout -s KILL 1800 python scripts/skrl/eval_compare.py --task SpiderCmp$group --run $run --steps $EVAL_STEPS > logs/run/eval_$name.log 2>&1
    [ -f logs/eval/$name.json ] && log "$name 評估完成" || log "$name 評估失敗，看 logs/run/eval_$name.log"
  done
done
[ -f logs/eval/SpiderCmpPureCPG.json ] || python scripts/skrl/eval_compare.py --task SpiderCmpPureCPG > logs/run/eval_PureCPG.log 2>&1
log "全部完成"
