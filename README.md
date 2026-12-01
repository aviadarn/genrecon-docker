# genrecon-docker

A Docker image for [GenRecon](https://github.com/kasothaphie/GenRecon) (scene reconstruction from posed
smartphone images) with everything prebuilt, so a rented GPU box can start reconstructing in minutes
instead of compiling for an hour or more.

`ghcr.io/aviadarn/genrecon:latest`

**In the image**
- CUDA 12.6, Python 3.10, torch 2.6.0 (cu126), flash-attn 2.7.3
- nvdiffrast, nvdiffrec, CuMesh, FlexGEMM, o-voxel, all compiled for sm_80 / sm_86 / sm_89 (+PTX)
- GenRecon at a pinned commit, with the DINOv3 path in `configs/pipelines/*.json` pointed at
  `/root/weights/dinov3-vitl16`
- `/opt/genrecon-run/`: `fetch_weights.sh`, `box_run.sh`, `deadline.sh`, `check_env.py`

**Not in the image**
- Model weights. `fetch_weights.sh` downloads GenRecon's checkpoints (TUM, 13.7 GB) and the three
  TRELLIS decoders inference uses (Hugging Face, 2.0 GB) at run time. It also adds the
  `config.json` that the released checkpoints lack (GenRecon issue #7).
- DINOv3. It is gated by Meta; bring your own copy to `/root/weights/dinov3-vitl16`.
- Any scene data.

## Use on vast.ai

```sh
vastai create instance <offer> --image ghcr.io/aviadarn/genrecon:latest --disk 100 --ssh --direct
# on the box
tmux new -d -s deadline "bash /opt/genrecon-run/deadline.sh 5"     # hard stop after 5 h
tmux new -d -s job "bash /opt/genrecon-run/box_run.sh > /root/job.log 2>&1"
# from your machine: upload DINOv3 + the scene, then
#   rsync -a dinov3-vitl16 root@BOX:/root/weights/
#   rsync -a genrecon_scene root@BOX:/root/house/      # rgb/ + colmap/{cameras,images,points3D}.txt, z-up, metres
#   ssh root@BOX touch /root/house/READY
```

Before downloading anything, `box_run.sh` runs `check_env.py`: it imports every module the
inference path uses (including ones imported lazily mid-run, such as open3d) and runs small CUDA,
flash-attn and open3d calls. CI runs `check_env.py --static`, which needs no GPU and also runs `ldd`
on every compiled library to catch missing system libraries.

`box_run.sh` writes `/root/house/STATUS` (`JOB_DONE`, `JOB_FAILED rc=N` or `SETUP_FAILED ...`) and
then stops the instance with the box's own scoped `CONTAINER_API_KEY`. The output is in
`/root/house/genrecon_out/scene.glb`.

## Build

The GitHub Actions workflow builds and pushes on every change to `Dockerfile` or `scripts/`, or
when run by hand (`gh workflow run build-image`).
