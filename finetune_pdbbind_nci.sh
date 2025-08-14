# #!/bin/bash
# # Fine-tune LigUnity on PDBbind with NCI prediction
# save_dir=/hdd/ssd_data/liuyihong/LigUnity/save/pdbbind_deduplicate_01
# mkdir -p $save_dir
# n_gpu=1
# MASTER_PORT=29501
# ckpt_path="/hdd/ssd_data/liuyihong/LigUnity/pretrained/checkpoint_avg_41-50.pt"
# data_path="/hdd/ssd_data/liuyihong/LigUnity/data/pdbbind"  # directory containing processed PDBbind LMDB files
# nci_path="/hdd/ssd_data/liuyihong/PLIP/code/nci_residue_vector_pdbbind.jsonl"  # residue level NCI frequencies

# CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=$n_gpu --master_port=$MASTER_PORT \
#     $(which unicore-train) $data_path --user-dir /hdd/ssd_data/liuyihong/LigUnity/unimol --task train_task \
#     --loss rank_softmax --arch protein_ranking \
#     --restore-model $ckpt_path \
#     --nci-freq-path $nci_path --nci-weight 1.0 --rank-weight 0 --contras-weight 1.0\
#     --max-lignum 16 --batch-size 8 --batch-size-valid 32 --max-epoch 50 \
#     --valid-subset valid --valid-set '' \
#     --optimizer adam --lr 1e-5 --bf16 --find-unused-parameters \
#     --save-dir $save_dir --num-workers 0

#!/usr/bin/env bash
# Fine-tune LigUnity on PDBbind with NCI prediction

set -Eeuo pipefail

# ---------- Paths ----------
save_dir="/hdd/ssd_data/liuyihong/LigUnity/save/pdbbind_deduplicate_weight_half"
ckpt_path="/hdd/ssd_data/liuyihong/LigUnity/pretrained/checkpoint_avg_41-50.pt"
data_path="/hdd/ssd_data/liuyihong/LigUnity/data/pdbbind"  # processed PDBbind LMDB root
nci_path="/hdd/ssd_data/liuyihong/PLIP/code/nci_residue_vector_pdbbind.jsonl"

mkdir -p "$save_dir"

# ---------- Dist / HW ----------
n_gpu=1
MASTER_PORT=29501
export CUDA_VISIBLE_DEVICES=0
# reduce fragmentation + help large allocs
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128,garbage_collection_threshold:0.8"

# ---------- Batching (micro-batch x update-freq = effective batch) ----------
MB=3             # micro-batch per GPU (lower to ease OOM)
UF=8             # gradient accumulation
VB=32            # validation batch size
EPOCHS=50
LR=1e-5



# ---------- Run ----------
torchrun --nproc_per_node="$n_gpu" --master_port="$MASTER_PORT" \
  $(which unicore-train) $data_path \
  --user-dir /hdd/ssd_data/liuyihong/LigUnity/unimol \
  --task train_task \
  --loss rank_softmax \
  --arch protein_ranking \
  --restore-model "$ckpt_path" \
  --nci-freq-path "$nci_path" \
  --nci-weight 0.5 \
  --rank-weight 0 \
  --contras-weight 1.0 \
  --max-lignum 16 \
  --batch-size "$MB" \
  --update-freq "$UF" \
  --batch-size-valid "$VB" \
  --max-epoch "$EPOCHS" \
  --valid-subset valid \
  --valid-set '' \
  --optimizer adam \
  --lr "$LR" \
  --bf16 \
  --find-unused-parameters \
  --num-workers 0 \
  --save-dir "$save_dir" 2>&1 | tee "$save_dir/train.log"
