#!/bin/bash
# Download GenRecon's checkpoints (TUM server) and the TRELLIS models (Hugging Face) on the box.
#
# The released .pt files ship without the training config.json that GenRecon's load_train_config()
# looks for at <run>/config.json beside <run>/ckpts/<name>.pt (GenRecon issue #7), so each checkpoint
# gets a run dir with its config copied from configs/gen.
W=${GENRECON_WEIGHTS:-/root/weights/genrecon}

fetch() {   # <run dir> <checkpoint file> <config under configs/gen>
  mkdir -p "$W/$1/ckpts" && cp "/opt/GenRecon/configs/gen/$3" "$W/$1/config.json" || return 1
  cd "$W/$1/ckpts" || return 1
  for try in 1 2 3; do
    wget -q -c "https://kaldir.vc.cit.tum.de/genrecon/$2" && return 0
    sleep 10
  done
  return 1
}

# the three checkpoints (13.7 GB) in parallel with the TRELLIS download (19.5 GB)
fetch ss sparse_structure.pt ss_flow_img/genrecon.json & p1=$!
fetch shape shape_slat.pt slat_flow_img2shape/genrecon_512.json & p2=$!
fetch tex texture_slat.pt slat_flow_imgshape2tex/genrecon_512.json & p3=$!
python -c "
from huggingface_hub import snapshot_download
for r in ['microsoft/TRELLIS.2-4B', 'microsoft/TRELLIS-image-large']: print(snapshot_download(r))
" || exit 1
wait $p1 && wait $p2 && wait $p3 || exit 1
echo WEIGHTS_OK
