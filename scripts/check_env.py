"""Check that this environment has everything GenRecon's inference path needs.

    python check_env.py           on a GPU box: import every module, then run small CUDA,
                                  flash-attn and open3d calls
    python check_env.py --static  without a GPU (CI): find every module without importing the
                                  CUDA ones, and ldd every compiled library for missing system libs

The module list is every third-party import reachable from reconstruct_scene.py and
chunked_to_glb.py, including imports done inside functions (open3d is one: it is imported only
during point cleaning, minutes into a run). Alternative backends GenRecon can use but does not
need here (spconv, torchsparse, xformers, flash-attn 3) are left out.
"""
import importlib
import importlib.util
import pathlib
import subprocess
import sys
import sysconfig

MODULES = [
    "torch", "torchvision", "numpy", "scipy", "PIL", "cv2", "imageio", "easydict", "tqdm",
    "pandas", "matplotlib", "trimesh", "plyfile", "open3d", "utils3d", "zstandard", "lpips",
    "safetensors", "huggingface_hub", "transformers",
    "flash_attn", "flash_attn_2_cuda", "nvdiffrast.torch", "nvdiffrec_render", "cumesh",
    "flex_gemm", "o_voxel",
]
# provided by the NVIDIA driver on a GPU host, so absent in CI
DRIVER_LIBS = ("libcuda.so", "libnvidia-")
# optional plugins that are never loaded here (open3d's TensorFlow ops need TensorFlow)
SKIP_LIBS = ("open3d_tf_ops",)


def static_check() -> list[str]:
    errors = []
    for name in MODULES:
        top = name.split(".")[0]
        if importlib.util.find_spec(top) is None:
            errors.append(f"module not installed: {name}")
    site = pathlib.Path(sysconfig.get_paths()["purelib"])
    libs = [p for p in site.rglob("*.so*") if p.is_file() and not p.name.startswith(SKIP_LIBS)]
    # ldd cannot see libraries a wheel bundles and loads itself (torch extensions find libtorch.so
    # because torch is imported first; pillow.libs/ entries load each other), so a dependency only
    # counts as missing when no file of that name exists anywhere in site-packages either.
    bundled = {p.name for p in site.rglob("*.so*")}
    missing = {}
    for lib in libs:
        out = subprocess.run(["ldd", str(lib)], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if "not found" in line:
                dep = line.split("=>")[0].strip()
                if not dep.startswith(DRIVER_LIBS) and dep not in bundled:
                    missing.setdefault(dep, []).append(str(lib.relative_to(site)))
    for dep, users in sorted(missing.items()):
        errors.append(f"system library missing: {dep} (needed by {users[0]} and {len(users) - 1} more)")
    print(f"static: {len(MODULES)} modules, {len(libs)} compiled libraries checked")
    return errors


def gpu_check() -> list[str]:
    errors = []
    for name in MODULES:
        try:
            importlib.import_module(name)
        except Exception as e:  # noqa: BLE001 - report every failure, not just the first
            errors.append(f"import {name}: {type(e).__name__}: {e}")
    if errors:
        return errors

    import numpy as np
    import open3d as o3d
    import torch
    from flash_attn import flash_attn_func

    if not torch.cuda.is_available():
        return ["torch.cuda.is_available() is False"]
    print("GPU:", torch.cuda.get_device_name(0),
          f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB")

    q = torch.randn(1, 128, 8, 64, device="cuda", dtype=torch.bfloat16)
    out = flash_attn_func(q, q, q)
    torch.cuda.synchronize()
    if not torch.isfinite(out).all():
        errors.append("flash-attn returned non-finite values")

    # the same two filters inference/get_chunks.py runs on the COLMAP points
    pts = np.random.default_rng(0).normal(size=(5000, 3))
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=3.0)
    pcd, _ = pcd.remove_radius_outlier(nb_points=7, radius=0.5)
    if len(pcd.points) == 0:
        errors.append("open3d outlier removal kept no points")
    return errors


def main() -> int:
    errors = static_check() if "--static" in sys.argv else gpu_check()
    for e in errors:
        print("FAIL", e)
    if errors:
        return 1
    print("ENV_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
