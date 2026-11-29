"""Render a fixed paired episode from saved states, without rerunning optimization."""

import argparse
import json
import os
from pathlib import Path

import imageio.v2 as imageio
import imageio.v3 as iio
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from physics_mpc.arm import TwoLinkArm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--task-seed", type=int, default=7001)
    parser.add_argument("--condition", default="ood_joint")
    args = parser.parse_args()
    run = args.run.resolve()
    report = json.loads((run/"results.json").read_text())
    rows = [next(r for r in report["episodes"] if r["kind"] == kind
                 and r["task_seed"] == args.task_seed and r["condition"] == args.condition
                 and r["model_seed"] in (None, 42)) for kind in ("physics", "mlp", "residual")]
    data = []
    for row in rows:
        with np.load(run/row["file"], allow_pickle=False) as archive:
            data.append({key: archive[key] for key in ("states", "reference_states", "time")})
    plant = TwoLinkArm(run/"model.xml", rows[0]["payload_kg"], rows[0]["damping"])
    goal = TwoLinkArm(run/"model.xml")
    # Frame the arm above the caption; camera changes do not alter saved dynamics.
    camera = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_CAMERA, "overview")
    position, target_view = np.array([-1.5, -2.4, 1.6]), np.array([0., 0., 0.9])
    zaxis = position-target_view
    zaxis /= np.linalg.norm(zaxis)
    xaxis = np.cross([0., 0., 1.], zaxis)
    xaxis /= np.linalg.norm(xaxis)
    yaxis = np.cross(zaxis, xaxis)
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.column_stack((xaxis, yaxis, zaxis)).reshape(-1))
    plant.model.cam_pos[camera], plant.model.cam_quat[camera] = position, quaternion
    plant.model.cam_fovy[camera] = 30
    site = mujoco.mj_name2id(goal.model, mujoco.mjtObj.mjOBJ_SITE, "end_effector")
    font = ImageFont.load_default(size=15)
    os.environ["IMAGEIO_FFMPEG_EXE"] = imageio_ffmpeg.get_ffmpeg_exe()
    names = ("Nominal physics", "MLP (seed 42)", "Physics + residual (seed 42)")
    fps = 30
    frames = round(min(d["time"][-1] for d in data)*fps)+1
    output = run/"tracking_demo.mp4"
    with mujoco.Renderer(plant.model, height=352, width=480) as renderer, \
            imageio.get_writer(output, fps=fps, codec="libx264", quality=7, macro_block_size=16) as writer:
        for frame in range(frames):
            index = min(round(frame/fps/report["control_dt"]), len(data[0]["states"])-1)
            goal.reset(data[0]["reference_states"][index])
            target = goal.data.site_xpos[site].copy()
            panels = []
            for row, trajectory, title in zip(rows, data, names, strict=True):
                plant.reset(trajectory["states"][index])
                renderer.update_scene(plant.data, camera="overview")
                geom = renderer.scene.geoms[renderer.scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([0.075, 0.075, 0.075]), target, np.eye(3).reshape(-1),
                    np.array([1, 0.15, 0.15, 0.4], dtype=np.float32))
                renderer.scene.ngeom += 1
                image = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, 480, 64), fill=(20, 24, 30))
                draw.text((10, 5), title, font=font, fill="white")
                draw.text((10, 25), f"t={frame/fps:.2f}s   red sphere: reference endpoint", font=font, fill="white")
                draw.text((10, 45), f"{args.condition} / task {args.task_seed} / RMSE {row['position_rmse_rad']:.4f} rad",
                          font=font, fill="white")
                panels.append(np.asarray(image))
            combined = np.concatenate(panels, axis=1)
            writer.append_data(combined)
            if frame == 0:
                iio.imwrite(run/"tracking_demo_preview.png", combined)
    print(f"Rendered {frames} frames: {output}")


if __name__ == "__main__":
    main()
