"""Simulate DF, S and R on the scanned side-lying mannequin using the FR5."""
from argparse import ArgumentParser
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.interpolate import RectBivariateSpline
from scipy.spatial.transform import Rotation

from build_side_back_scan import SCENE
from run_contact_sim import DEFAULT_CONFIG, EXPERIMENT_ROOT, TEMPLATES, generate, get_templates, write_csv
from run_fairino_r_sim import SEED, STEP, position_target, vector

ORIGINAL_SCENE = SCENE.parent / "MuJoCo_FR5揉法/scene.xml"
REPO = EXPERIMENT_ROOT.parent
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "03_实验/01_仿真/FR5侧背_实扫"
MOTION_NAMES = {"DF": "点分", "S": "顺筋", "R": "揉"}
# Scan axes u, v and h map to -world Y, +world Z and -world X.
SCAN_AXES = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
ANCHOR_WORLD = np.array([0.57, -0.035, 0.402])
CLEARANCE = 0.012
TCP_LENGTH = 0.06825001
CONTROL_STRIDE = 4
NORMAL_GAIN_M_PER_N_S = 0.003
VIDEO_VIEW_WIDTH = 640
VIDEO_HEIGHT = 360
TRACE_COLUMNS = (
    "time_s", "stage", "phase_cycles", "normal_target_N", "normal_actual_N",
    "target_x_m", "target_y_m", "target_z_m", "tcp_x_m", "tcp_y_m", "tcp_z_m",
    "target_u_m", "target_v_m", "tcp_u_m", "tcp_v_m", "orientation_error_deg",
    "tangential_error_mm", "target_indent_mm", "contact_count",
    "reaction_x_N", "reaction_y_N", "reaction_z_N", "moment_x_Nm", "moment_y_Nm", "moment_z_Nm",
    "template_local_fx_N", "template_local_fy_N", "template_local_mx_Nm",
    "template_local_my_Nm", "template_local_mz_Nm",
    "j1_rad", "j2_rad", "j3_rad", "j4_rad", "j5_rad", "j6_rad",
)


class BackSurface:
    def __init__(self):
        with np.load(SCENE / "surface.npz") as scan:
            self.u, self.v, self.h, self.support = (scan[k] for k in ("u", "v", "h", "support"))
        self.spline = RectBivariateSpline(self.v, self.u, self.h)
        self.origin = ANCHOR_WORLD - SCAN_AXES @ [0, 0, float(self.spline.ev(0, 0))]

    def frames(self, xy):
        v, u = xy.T
        support_x = np.searchsorted(self.u, u)
        support_y = np.searchsorted(self.v, v)
        if not (np.all((0 < support_x) & (support_x < len(self.u)))
                and np.all((0 < support_y) & (support_y < len(self.v)))):
            raise ValueError("Motion leaves the scanned side-back grid.")
        for dy, dx in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
            if not np.all(self.support[support_y + dy, support_x + dx]):
                raise ValueError("Motion crosses an area without measured depth.")
        surface = self.origin + np.column_stack((u, v, self.spline.ev(v, u))) @ SCAN_AXES.T
        normals = np.column_stack((-self.spline.ev(v, u, dy=1),
                                   -self.spline.ev(v, u, dx=1), np.ones(len(u)))) @ SCAN_AXES.T
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        tangent = np.array([0, 0, 1]) - normals * normals[:, 2, None]
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        orient = Rotation.from_matrix(np.stack((tangent, np.cross(-normals, tangent), -normals), axis=2))
        return surface, normals, orient


def write_scene(surface, settings):
    root = ET.parse(ORIGINAL_SCENE).getroot()
    root.set("model", "FR5 side-back RGB-D")
    assets = root.find("asset")
    for mesh in assets.findall("mesh"):
        relative = Path(mesh.get("file").split("/robots/", 1)[-1])
        mesh.set("file", os.path.relpath(REPO / "robots" / relative, SCENE))
    stl = REPO / "按摩头/按摩头三代.STL"
    ET.SubElement(assets, "mesh", name="third_generation_head",
                  file=os.path.relpath(stl, SCENE), scale="0.001 0.001 0.001", maxhullvert="128")
    ET.SubElement(assets, "mesh", name="scan_visual", file="mannequin.obj")
    ET.SubElement(assets, "texture", name="scan_color", type="2d", file="mannequin.png")
    ET.SubElement(assets, "material", name="skin", texture="scan_color", specular="0.15", shininess="0.2")
    ET.SubElement(assets, "hfield", name="scan_surface", file="back.hfield",
                  size=vector([np.ptp(surface.u) / 2, np.ptp(surface.v) / 2, surface.h.max(), 0.008]))

    world = root.find("worldbody")
    for name in ("compliant_pad", "pace_wheel"):
        world.remove(world.find(f"body[@name='{name}']"))
    wrist = world.find(".//body[@name='wrist3_link']")
    wrist.remove(wrist.find("body[@name='massage_head']"))
    tool = ET.SubElement(wrist, "body", name="massage_head", pos="0 0 0.099")
    ET.SubElement(tool, "geom", name="head", type="mesh", mesh="third_generation_head",
                  mass="0.16", rgba="0.09 0.29 0.57 1")
    ET.SubElement(tool, "site", name="tcp", pos=f"0 0 {TCP_LENGTH}", size="0.001", rgba="0 0.8 1 0")

    dummy = ET.SubElement(world, "body", name="scanned_mannequin", pos=vector(surface.origin),
                          xyaxes=vector(np.r_[SCAN_AXES[:, 0], SCAN_AXES[:, 1]]))
    ET.SubElement(dummy, "geom", name="scan_visual", type="mesh", mesh="scan_visual", material="skin",
                  contype="0", conaffinity="0")
    ET.SubElement(dummy, "geom", name="back", type="hfield", hfield="scan_surface",
                  pos=vector([surface.u.mean(), surface.v.mean(), 0]), rgba="0 0 0 0",
                  contype="2", conaffinity="1")
    bench_z = surface.origin[2] + surface.v[0] + 0.012
    ET.SubElement(world, "geom", name="bench", type="box", pos=vector([0.794, 0.015, bench_z - 0.035]),
                  size="0.285 0.62 0.035", rgba="0.15 0.22 0.25 1", contype="2", conaffinity="1")
    ET.SubElement(world, "geom", name="floor", type="plane", pos="0 0 -0.003",
                  size="2 2 0.02", rgba="0.16 0.20 0.23 1", contype="0", conaffinity="0")
    for x, y in ((0.60, -0.51), (0.60, 0.54), (0.99, -0.51), (0.99, 0.54)):
        ET.SubElement(world, "geom", type="box", pos=vector([x, y, (bench_z - 0.035) / 2]),
                      size=vector([0.025, 0.025, (bench_z - 0.035) / 2]),
                      rgba="0.22 0.29 0.31 1", contype="0", conaffinity="0")
    ET.SubElement(world, "light", pos="-0.7 -0.9 1.9", dir="0.6 0.6 -1", diffuse="0.47 0.47 0.47")
    ET.SubElement(world, "light", pos="1.3 0.9 1.25", dir="-1 -0.6 -0.8", diffuse="0.19 0.21 0.23", castshadow="false")
    # Camera points at the palm-sized working area while keeping the arm and mannequin visible.
    add_camera(world, "overview", [-0.85, 1.12, 1.18], [0.43, 0.045, 0.30], 35)
    add_camera(world, "closeup", [0.37, -0.36, 0.51], [0.548, -0.035, 0.407], 30)
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="960", offheight="540")
    ET.SubElement(visual, "headlight", ambient="0.24 0.24 0.24", diffuse="0.26 0.26 0.26")
    ET.SubElement(visual, "rgba", haze="0.15 0.20 0.23 1")
    root.find("option").set("cone", "elliptic")
    contact = root.find("contact")
    contact.remove(contact.find("pair"))
    friction = float(settings["friction_coefficient"])
    ET.SubElement(contact, "pair", geom1="head", geom2="back", condim="3",
                  friction=vector([friction, friction, 0.001, 0.0001, 0.0001]),
                  solref="-6000 -50", solreffriction="0.055 1", solimp="0.022 0.07 0.008 0.5 2")
    actuator = root.find("actuator")
    actuator.remove(actuator.find("velocity"))
    root.remove(root.find("sensor"))
    # Default robot masks permit robot/bench and robot/mannequin collisions.
    ET.indent(root, space="  ")
    path = SCENE / "scene.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def add_camera(world, name, eye, target, fovy):
    forward = np.asarray(target) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    ET.SubElement(world, "camera", name=name, pos=vector(eye), xyaxes=vector(np.r_[right, up]),
                  fovy=str(fovy))


def initial_joints(model, ik, position, orientation):
    reference = np.deg2rad(json.loads(SEED.read_text())["reference_joint_deg"])
    offsets = [(0, 0, 0, 0)]
    offsets += [(j2, j3, j4, j6) for j2, j3 in ((-25, 30), (0, 0), (30, -35), (-55, -95))
                for j4 in (0, -75) for j6 in (0, -75, 75, 150)]
    best = None
    best_score = float("inf")
    for offset in offsets:
        q = reference.copy()
        q[[1, 2, 3, 5]] += np.deg2rad(offset)
        ik.qpos[:] = np.clip(q, model.jnt_range[:, 0], model.jnt_range[:, 1])
        try:
            result = position_target(model, ik, position, orientation, iterations=120).copy()
        except RuntimeError:
            continue
        mj.mj_fwdPosition(model, ik)
        if ik.ncon == 0:
            score = np.linalg.norm(result - reference)
            if score < best_score:
                best, best_score = result, score
    if best is None:
        raise RuntimeError(f"No collision-free FR5 approach pose found at {position}")
    ik.qpos[:] = best
    return best


def reaction(model, data, head, back, tcp, wrench):
    force, moment = np.zeros(3), np.zeros(3)
    count = 0
    for index in range(data.ncon):
        contact = data.contact[index]
        if contact.efc_address < 0:
            continue
        if {contact.geom1, contact.geom2} != {head, back}:
            names = tuple(model.geom(g).name or model.geom(g).bodyid[0]
                          for g in (contact.geom1, contact.geom2))
            raise RuntimeError(f"Unintended collision {names} at {data.time:.3f} s")
        mj.mj_contactForce(model, data, index, wrench)
        frame = contact.frame.reshape(3, 3).T
        sign = 1 if contact.geom2 == head else -1
        applied = sign * (frame @ wrench[:3])
        force += applied
        moment += sign * (frame @ wrench[3:]) + np.cross(contact.pos - tcp.xpos, applied)
        count += 1
    return force, moment, count


def video_writer(path):
    import imageio_ffmpeg

    size = (2 * VIDEO_VIEW_WIDTH, VIDEO_HEIGHT)
    writer = imageio_ffmpeg.write_frames(str(path), size, fps=25, codec="libx264",
                                        pix_fmt_out="yuv420p", macro_block_size=2)
    writer.send(None)
    return writer


def run_trial(model, surface, case, settings, output, render, live):
    positions, normals, orientation = surface.frames(case.xy_target)
    attitude = orientation * Rotation.from_quat(case.relative_quaternion[:, [1, 2, 3, 0]])
    data, ik = mj.MjData(model), mj.MjData(model)
    data.qpos[:] = initial_joints(model, ik, positions[0] + CLEARANCE * normals[0], attitude[0])
    data.ctrl[:] = data.qpos
    head, back = model.geom("head").id, model.geom("back").id
    tcp = data.site("tcp")
    mj.mj_forward(model, data)
    wrench = np.empty(6)
    trace = []
    indent, filtered, loss_time = -CLEARANCE, 0.0, 0.0
    a = 1 - np.exp(-STEP / 0.024)
    strongest = 0.0
    velocity_limit = settings["contact"]["normal_velocity_limit_m_per_s"]
    with ExitStack() as stack:
        renderer, writer, viewer = None, None, None
        panels = None
        if render:
            renderer = stack.enter_context(mj.Renderer(model, height=VIDEO_HEIGHT, width=VIDEO_VIEW_WIDTH))
            writer = video_writer(output / "仿真录像.mp4")
            stack.callback(writer.close)
            panels = np.zeros((VIDEO_HEIGHT, 2 * VIDEO_VIEW_WIDTH, 3), dtype=np.uint8)
        if live:
            from mujoco.viewer import launch_passive
            viewer = stack.enter_context(launch_passive(model, data, show_left_ui=False, show_right_ui=False))
            viewer.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = model.camera("overview").id
        started = time.monotonic()
        for i, t in enumerate(case.time):
            stage = case.stage[i]
            n = normals[i]
            force, moment, count = reaction(model, data, head, back, tcp, wrench)
            press = max(0.0, float(force @ n))
            filtered += a * (press - filtered)
            if stage == "approach":
                indent = -CLEARANCE * max(0.0, 1 - t / settings["approach_s"])
            elif stage == "clear":
                indent = max(-CLEARANCE, indent - 0.040 * STEP)
            else:
                rate = np.clip(NORMAL_GAIN_M_PER_N_S * (case.force[i] - filtered),
                               -velocity_limit, velocity_limit)
                indent = np.clip(indent + rate * STEP, -CLEARANCE, 0.015)
            goal = positions[i] - indent * n
            if i % CONTROL_STRIDE == 0:
                data.ctrl[:] = position_target(model, ik, goal, attitude[i])
            data.qfrc_applied[:] = data.qfrc_bias
            error = tcp.xpos - positions[i]
            tangent_error = 1000 * np.linalg.norm(error - n * (error @ n))
            loss_time += STEP if stage == "loaded" and count == 0 else 0
            strongest = max(press, strongest)
            if not np.isfinite(press) or press > 60:
                raise RuntimeError(f"Invalid contact force {press:.3f} N at {t:.3f} s")
            if i % 5 == 0 or i == len(case.time) - 1:
                relative = SCAN_AXES.T @ (tcp.xpos - surface.origin)
                actual_rotation = Rotation.from_matrix(tcp.xmat.reshape(3, 3))
                angle_error = np.rad2deg((attitude[i] * actual_rotation.inv()).magnitude())
                trace.append((t, stage, case.command_phase[i], case.force[i], press, *goal, *tcp.xpos,
                              *case.xy_target[i, ::-1], *relative[:2], angle_error, tangent_error,
                              1000 * indent, count, *force, *moment, *case.lateral_ref[i],
                              *case.moment_ref[i], *data.qpos))
            if render and i % 40 == 0:
                for column, camera in enumerate(("overview", "closeup")):
                    renderer.update_scene(data, camera=camera)
                    left = column * VIDEO_VIEW_WIDTH
                    panels[:, left:left + VIDEO_VIEW_WIDTH] = renderer.render()
                writer.send(panels)
            if render and i == round(2.6 / STEP):
                for camera, name in (("overview", "场景预览.png"), ("closeup", "接触特写.png")):
                    renderer.update_scene(data, camera=camera)
                    Image.fromarray(renderer.render()).save(output / name)
            if viewer and i % 16 == 0:
                if not viewer.is_running():
                    raise RuntimeError("Viewer was closed before the trial finished.")
                viewer.sync()
                time.sleep(max(0.0, started + t - time.monotonic()))
            mj.mj_step(model, data)
            mj.mj_forward(model, data)
    write_csv(output / "仿真时序.csv", TRACE_COLUMNS, trace)
    loaded = np.asarray([row[2:] for row in trace if row[1] == "loaded"], dtype=float)
    if not np.isfinite(loaded).all():
        raise RuntimeError("Non-finite FR5 results")
    if loss_time > 0.20 or trace[-1][4] > 0.1:
        raise RuntimeError(f"Contact check failed. Loss {loss_time:.3f} s, final {trace[-1][4]:.3f} N")
    summary = {
        "motion": case.name,
        "duration_s": float(case.time[-1] + STEP),
        "loaded_normal_rmse_N": float(np.sqrt(np.mean((loaded[:, 1] - loaded[:, 2]) ** 2))),
        "peak_normal_N": strongest,
        "final_normal_N": trace[-1][4],
        "loaded_contact_loss_s": loss_time,
        "loaded_tangent_rmse_mm": float(np.sqrt(np.mean(loaded[:, 14] ** 2))),
        "loaded_attitude_rmse_deg": float(np.sqrt(np.mean(loaded[:, 13] ** 2))),
    }
    plot_trial(trace, output)
    return summary


def plot_trial(trace, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([row[0] for row in trace])
    values = np.asarray([row[2:] for row in trace], dtype=float)
    loaded = np.array([row[1] == "loaded" for row in trace])
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6), layout="constrained")
    axes[0].plot(t, values[:, 1], "--", label="Target")
    axes[0].plot(t, values[:, 2], label="Contact reaction")
    axes[0].axvspan(t[loaded][0], t[loaded][-1], color="0.75", alpha=0.25)
    axes[0].set(xlabel="Time (s)", ylabel="Normal force (N)")
    axes[1].plot(1000 * values[loaded, 9], 1000 * values[loaded, 10], "--", label="Target")
    axes[1].plot(1000 * values[loaded, 11], 1000 * values[loaded, 12], label="TCP")
    axes[1].set(xlabel="Along back, headward (mm)", ylabel="Across back (mm)", aspect="equal")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(output / "力与轨迹.png", dpi=145)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--motion", choices=(*MOTION_NAMES, "all"), default="all")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--rebuild-scene", action="store_true", help="Update the scene XML after rescanning.")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8-sig"))
    settings["sample_time_s"] = STEP
    surface = BackSurface()
    path = SCENE / "scene.xml"
    if args.rebuild_scene or not path.is_file():
        write_scene(surface, settings["contact"])
    model = mj.MjModel.from_xml_path(str(path))
    compiled_height = model.hfield_data.reshape(surface.h.shape) * model.hfield_size[0, 2]
    if not np.allclose(compiled_height, surface.h, atol=1e-7):
        raise ValueError("The scene and scanned surface differ. Rerun with --rebuild-scene.")
    model.pair_friction[0, :2] = settings["contact"]["friction_coefficient"]
    templates = get_templates(TEMPLATES)
    chosen = MOTION_NAMES if args.motion == "all" else (args.motion,)
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for group in chosen:
        output = args.output / f"{group}_{MOTION_NAMES[group]}"
        output.mkdir(exist_ok=True)
        case = generate(group, group, "fixed", "nominal", settings, templates[group])
        summary = run_trial(model, surface, case, settings, output, not args.no_video, args.viewer)
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    (args.output / "实验指标.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
