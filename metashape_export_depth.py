"""Run INSIDE Metashape Professional (Tools > Run Script) on each scene's project.

Exports the MVS depth maps (not mesh-rendered depth) for every aligned camera:
  <out>/<scene>/DSC_xxxx_mvs_depth.tif   float32, Metashape internal units, 0 = hole
  <out>/<scene>/scale.txt                multiply by this to get meters

Before running: the chunk must still hold its depth maps. If it reports
"no depth maps", rebuild them (Workflow > Build Depth Maps) with depth maps
kept (Preferences > Advanced > keep depth maps, wording may differ by version),
and do not let a later step delete them.
Record the quality / filtering you used in metashape_settings.txt.
"""
import os

import Metashape

OUT = r"C:\GAI_final\mvs_depth"  # <- change to your output folder

doc = Metashape.app.document
chunk = doc.chunk
scene = chunk.label
out = os.path.join(OUT, scene)
os.makedirs(out, exist_ok=True)

if chunk.depth_maps is None or len(chunk.depth_maps.keys()) == 0:
    raise RuntimeError("This chunk has no stored depth maps: rebuild them and keep them.")

# Same factor that was used for the mesh export (renderDepth * scale = meters).
scale = chunk.transform.scale if chunk.transform.scale else 1.0
with open(os.path.join(out, "scale.txt"), "w") as f:
    f.write(f"{scale}\n")

done, skipped = 0, []
for cam in chunk.cameras:
    if cam.transform is None or cam not in chunk.depth_maps.keys():
        skipped.append(cam.label)
        continue
    img = chunk.depth_maps[cam].image()
    img.save(os.path.join(out, f"{cam.label}_mvs_depth.tif"))
    done += 1

print(f"{scene}: exported {done} depth maps to {out}, scale {scale}")
print(f"skipped (unaligned or no depth map): {skipped}")
