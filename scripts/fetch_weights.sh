#!/bin/bash
# Download GenRecon's checkpoints (TUM server) and the TRELLIS models (Hugging Face) on the box.
#
# The released .pt files ship without the training config.json that GenRecon's load_train_config()
# looks for at <run>/config.json beside <run>/ckpts/<name>.pt (GenRecon issue #7), so each checkpoint
# gets a run dir with its config copied from configs/gen.
W=${GENRECON_WEIGHTS:-/root/weights/genrecon}

# 16 parallel ranges per file, dropping any connection under 1 MB/s: single connections to the TUM
# server often stall at ~0.3 MB/s. aria2 keeps a .aria2 progress file, so a retry resumes safely.
# The size is checked against the server's Content-Length, and the zip CRCs (a .pt file is a zip
# archive) are tested before the file is accepted.
fetch() {   # <run dir> <checkpoint file> <config under configs/gen>
  local url="https://kaldir.vc.cit.tum.de/genrecon/$2"
  mkdir -p "$W/$1/ckpts" && cp "/opt/GenRecon/configs/gen/$3" "$W/$1/config.json" || return 1
  cd "$W/$1/ckpts" || return 1
  for try in 1 2 3; do
    aria2c -q -c -x 16 -s 16 -k 64M --lowest-speed-limit=1M --max-tries=0 --retry-wait=2 \
      --file-allocation=none "$url" || { sleep 10; continue; }
    want=$(curl -sI "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}')
    if [ "$(stat -c %s "$2")" = "$want" ] && python -c "import sys, zipfile; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)" "$2"; then
      echo "$2 OK ($want bytes, CRC checked)"; return 0
    fi
    echo "$2 failed the size/CRC check, downloading again"; rm -f "$2" "$2.aria2"
  done
  return 1
}

# The three checkpoints (13.7 GB) in parallel with the TRELLIS decoders (2.0 GB).
# Inference loads only three decoders from Hugging Face; the flow models are built from GenRecon's
# configs and checkpoints, and the TRELLIS flow weights named in those configs are for training only.
fetch ss sparse_structure.pt ss_flow_img/genrecon.json & p1=$!
fetch shape shape_slat.pt slat_flow_img2shape/genrecon_512.json & p2=$!
fetch tex texture_slat.pt slat_flow_imgshape2tex/genrecon_512.json & p3=$!
python -c "
from huggingface_hub import snapshot_download
for repo, name in [('microsoft/TRELLIS-image-large', 'ss_dec_conv3d_16l8_fp16'),
                   ('microsoft/TRELLIS.2-4B', 'shape_dec_next_dc_f16c32_fp16'),
                   ('microsoft/TRELLIS.2-4B', 'tex_dec_next_dc_f16c32_fp16')]:
    print(snapshot_download(repo, allow_patterns=[f'ckpts/{name}.json', f'ckpts/{name}.safetensors']), name)
" || exit 1
wait $p1 && wait $p2 && wait $p3 || exit 1
echo WEIGHTS_OK
