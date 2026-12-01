#!/bin/bash
# On a vast.ai box started from this image, unattended:
#   fetch weights -> wait for the scene + DINOv3 upload (touch /root/house/READY when done) ->
#   reconstruct -> write /root/house/STATUS -> stop this instance (GPU billing ends, disk kept).
#
# Expects (uploaded by the user):
#   /root/weights/dinov3-vitl16/            DINOv3 ViT-L/16 (gated by Meta; the user's own download)
#   /root/house/genrecon_scene/{rgb,colmap} images + z-up metric COLMAP text model (GenRecon --mode Iphone)
# Stops the box with the box's own CONTAINER_API_KEY (scoped to this instance); no user key needed.
export $(tr "\0" "\n" < /proc/1/environ | grep -E "^CONTAINER_API_KEY=|^CONTAINER_ID=" | xargs)
mkdir -p /root/house
stop_box() {
  echo "$1" > /root/house/STATUS; cat /root/house/STATUS; sleep 60
  vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"; exit 0
}

SCENE=${SCENE:-/root/house/genrecon_scene}
OUT=${OUT:-/root/house/genrecon_out}
W=/root/weights/genrecon

date -u; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# fail fast, before the 33 GB download, if anything does not load on this GPU/driver
cd /opt/GenRecon
# every third-party module the inference path imports, including the lazy ones (open3d is imported
# only inside point cleaning, which is how a missing libusb once got past this check), plus one real
# open3d outlier-removal call
python /opt/genrecon-run/check_env.py \
  && python reconstruct_scene.py --help > /dev/null && python chunked_to_glb.py --help > /dev/null \
  || stop_box "SETUP_FAILED imports"
echo GR_IMPORTS_OK
bash /opt/genrecon-run/fetch_weights.sh || stop_box "SETUP_FAILED weights"
date -u
until [ -f /root/house/READY ]; do sleep 20; done
[ -f /root/weights/dinov3-vitl16/config.json ] || stop_box "SETUP_FAILED no DINOv3 in /root/weights/dinov3-vitl16"

cd /opt/GenRecon
# not HF_HUB_OFFLINE: if inference ever wants a Hugging Face file fetch_weights.sh skipped, it
# downloads it instead of failing (DINOv3 is a local path, so nothing gated is requested)
export OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
python reconstruct_scene.py --mode Iphone --path "$SCENE" --output_path "$OUT" \
  --ss_ckpt $W/ss/ckpts/sparse_structure.pt --shape_ckpt $W/shape/ckpts/shape_slat.pt --tex_ckpt $W/tex/ckpts/texture_slat.pt \
  --num_imgs_per_scene 999 --chunk_size_factor 1.08 --stat_std_ratio 3.0 --radius_nb_points 7 --radius_m 0.2 \
  --pipeline_config configs/pipelines/texture.json --proj_batch_voxels 2048 \
  && python chunked_to_glb.py --inputs "$OUT/to_glb_inputs.pt" --chunk_inputs "$OUT/chunk_inputs.pt" --output_dir "$OUT"
rc=$?
date -u
if [ $rc -eq 0 ] && [ -f "$OUT/scene.glb" ]; then stop_box "JOB_DONE"; else stop_box "JOB_FAILED rc=$rc"; fi
