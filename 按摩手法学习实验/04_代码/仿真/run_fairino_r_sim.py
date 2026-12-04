"""Run four FAIRINO FR5 MuJoCo contact cases for R kneading."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from run_contact_sim import (
    DEFAULT_CONFIG, EXPERIMENT_ROOT, HERE, TEMPLATES, get_templates, interp,
    make_stages, planar_path, write_csv,
)

REPO = EXPERIMENT_ROOT.parent
FAIRINO = REPO / "robots/fairino"
DESCRIPTION = FAIRINO / "fairino_ros2/frcobot_ros2-master/fairino_description"
URDF = DESCRIPTION / "urdf/fairino5_v6.urdf"
SEED = FAIRINO / "back_posture_seed.json"
STEP = 0.001
EXPORT_STRIDE = 5
TOOL_RADIUS = 0.012
CLEARANCE = 0.003
CONTACT_ORIENTATION = Rotation.from_euler("x", 180, degrees=True)
CASES = ("nominal_fixed", "nominal_adaptive", "drift_fixed", "drift_adaptive")
TRACE_COLUMNS = (
    "time_s", "stage", "command_phase_cycles", "encoder_phase_cycles", "received_turn",
    "P_target_N", "P_actual_N", "X_target_mm", "Y_target_mm", "X_actual_mm", "Y_actual_mm",
    "Z_center_mm", "Fx_applied_N", "Fy_applied_N", "Mx_applied_Nm", "My_applied_Nm",
    "Mz_applied_Nm", "Fx_template_N", "Fy_template_N", "orientation_error_deg",
)


def rms(values):
    return np.sqrt(np.mean(np.square(values)))


def vector(values):
    return " ".join(str(value) for value in values)


def build_model(contact_config):
    urdf = ET.parse(URDF).getroot()
    extension = ET.SubElement(urdf, "mujoco")
    ET.SubElement(extension, "compiler", strippath="false", fusestatic="false")
    for mesh in urdf.iter("mesh"):
        mesh.set("filename", str(DESCRIPTION / mesh.get("filename").split("fairino_description/", 1)[1]))
    seed = np.deg2rad(json.loads(SEED.read_text())["reference_joint_deg"])
    with TemporaryDirectory() as temp:
        imported = mj.MjModel.from_xml_string(ET.tostring(urdf, encoding="unicode"))
        pose = mj.MjData(imported)
        pose.qpos[:] = seed
        mj.mj_forward(imported, pose)
        wrist = pose.body("wrist3_link")
        flange_rotation = Rotation.from_matrix(wrist.xmat.reshape(3, 3))
        tool_offset = np.array([0, 0, -0.110])
        center = wrist.xpos + tool_offset
        filename = str(Path(temp) / "fr5.xml")
        mj.mj_saveLastXML(filename, imported)
        root = ET.parse(filename).getroot()

    ET.SubElement(root, "option", timestep=str(STEP), integrator="implicitfast")
    wrist_body = root.find(".//body[@name='wrist3_link']")
    local_rotation = flange_rotation.inv() * CONTACT_ORIENTATION
    tool = ET.SubElement(wrist_body, "body", name="massage_head",
                         pos=vector(flange_rotation.inv().apply(tool_offset)),
                         quat=vector(local_rotation.as_quat(scalar_first=True)))
    ET.SubElement(tool, "geom", name="head", type="sphere", size=str(TOOL_RADIUS), mass="0.2")
    ET.SubElement(tool, "site", name="tcp", size="0.003")
    world = root.find("worldbody")
    pad_center = center + [0, 0, -TOOL_RADIUS - CLEARANCE - 0.020]
    pad = ET.SubElement(world, "body", name="compliant_pad", pos=vector(pad_center), gravcomp="1")
    ET.SubElement(pad, "joint", name="pad_travel", type="slide", axis="0 0 1",
                  stiffness=str(contact_config["stiffness_N_per_m"]),
                  damping=str(contact_config["damping_N_s_per_m"]))
    ET.SubElement(pad, "geom", name="pad", type="box", size="0.045 0.045 0.020", mass="0.18")
    encoder = ET.SubElement(world, "body", name="pace_wheel", pos="0.1 0 0.1")
    ET.SubElement(encoder, "joint", name="pace_angle", type="hinge", axis="0 0 1")
    ET.SubElement(encoder, "geom", type="cylinder", size="0.025 0.008", mass="0.05",
                  contype="0", conaffinity="0")
    contact = ET.SubElement(root, "contact")
    ET.SubElement(contact, "exclude", body1="base_link", body2="shoulder_link")
    ET.SubElement(contact, "pair", geom1="head", geom2="pad", condim="3",
                  friction=vector([contact_config["friction_coefficient"]] * 2 + [0.001, 0.0001, 0.0001]),
                  solref="0.025 1", solimp="0.55 0.85 0.003 0.5 2")
    actuator = ET.SubElement(root, "actuator")
    for joint, gain in zip(urdf.findall("joint"), (4200, 4200, 3200, 1600, 900, 650), strict=True):
        effort = float(joint.find("limit").get("effort"))
        ET.SubElement(actuator, "position", joint=joint.get("name"), kp=str(gain),
                      kv=str(0.025 * gain), forcerange=vector((-effort, effort)))
    ET.SubElement(actuator, "velocity", joint="pace_angle", kv="0.025")
    sensors = ET.SubElement(root, "sensor")
    ET.SubElement(sensors, "jointpos", joint="pace_angle", name="encoder")
    scene = ET.tostring(root, encoding="unicode")
    return mj.MjModel.from_xml_string(scene), scene, seed, center


class PhaseTracker:
    def __init__(self, nominal_period, settings):
        self.nominal = nominal_period
        self.period = nominal_period
        self.settings = settings
        self.phase = 0.0
        self.last_turn = 0
        self.last_time = 0.0

    def update(self, time, turn):
        settings = self.settings
        if turn:
            stamp = max(0.0, time - settings["assumed_delay_s"])
            measured = (stamp - self.last_time) / (turn - self.last_turn)
            measured = np.clip(measured, self.nominal * settings["period_min_relative"],
                               self.nominal * settings["period_max_relative"])
            weight = settings["period_update_weight"]
            self.period += weight * (measured - self.period)
            self.last_turn, self.last_time = turn, stamp
        speed = 1 / self.period
        desired = self.last_turn + (time - self.last_time) * speed
        limit = settings["max_frequency_correction_fraction"] * speed
        correction = np.clip(settings["phase_correction_rate_per_s"] *
                             (desired - self.phase - STEP * speed), -limit, limit)
        self.phase += STEP * (speed + correction)
        return self.phase


def contact_wrench(model, data):
    head = model.geom("head").id
    pad = model.geom("pad").id
    force = np.zeros(3)
    moment = np.zeros(3)
    wrench = np.zeros(6)
    for index in range(data.ncon):
        contact = data.contact[index]
        if contact.efc_address < 0:
            continue
        if {contact.geom1, contact.geom2} != {head, pad}:
            names = (model.geom(contact.geom1).name or contact.geom1,
                     model.geom(contact.geom2).name or contact.geom2)
            raise RuntimeError(f"Unexpected collision {names} at {data.time:.3f} s")
        mj.mj_contactForce(model, data, index, wrench)
        frame = contact.frame.reshape(3, 3).T
        sign = 1 if contact.geom1 == head else -1
        applied = sign * (frame @ wrench[:3])
        force += applied
        moment += sign * (frame @ wrench[3:]) + np.cross(contact.pos - data.site("tcp").xpos, applied)
    return force, moment


def position_target(model, ik, position, orientation, iterations=12):
    jac_pos = np.empty((3, model.nv))
    jac_rot = np.empty_like(jac_pos)
    tcp = ik.site("tcp")
    for _ in range(iterations):
        mj.mj_fwdPosition(model, ik)
        translation = position - tcp.xpos
        rotation = (orientation * Rotation.from_matrix(tcp.xmat.reshape(3, 3)).inv()).as_rotvec()
        if np.linalg.norm(translation) < 1e-5 and np.linalg.norm(rotation) < 1e-4:
            return ik.qpos[:6]
        mj.mj_jacSite(model, ik, jac_pos, jac_rot, tcp.id)
        jac = np.vstack((jac_pos[:, :6], jac_rot[:, :6] * 0.20))
        error = np.r_[translation, rotation * 0.20]
        change = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), error)
        ik.qpos[:6] = np.clip(ik.qpos[:6] + np.clip(change, -0.08, 0.08),
                              model.jnt_range[:6, 0], model.jnt_range[:6, 1])
    raise RuntimeError(f"IK did not converge for position {position}")


def run_case(model, seed, center, config, templates, name):
    settings = {**config, "sample_time_s": STEP}
    motion = settings["motions"]["R"]
    phase_config = settings["phase"]
    period = motion["nominal_period_s"]
    radius = motion["path_size_m"]
    base = motion["base_force_N"]
    loading, unloading, cycle, swing = templates
    time, stages, local, start, stop = make_stages(settings, motion)
    target_force = np.zeros(len(time))
    target_force[start:stop] = base
    target_force[stages == "loading"] = base * loading(np.linspace(0, 1, (stages == "loading").sum()))
    target_force[stages == "unloading"] = base * unloading(np.linspace(0, 1, (stages == "unloading").sum()))
    data, ik = mj.MjData(model), mj.MjData(model)
    ik.qpos[:6] = seed
    initial = center + [radius, 0, 0]
    data.qpos[:6] = position_target(model, ik, initial, CONTACT_ORIENTATION)
    data.ctrl[:6] = data.qpos[:6]
    data.joint("pace_angle").qvel[0] = 2 * np.pi / period
    tracker = PhaseTracker(period, phase_config)
    pending = deque()
    delay_steps = round(phase_config["cue_delay_s"] / STEP)
    drift = phase_config["drift_fraction_at_end"] if name.startswith("drift") else 0
    applied_phase = filtered_force = depth = 0.0
    encoder_start = 0.0
    last_turn = 0
    trace = []
    mj.mj_forward(model, data)
    for i, t in enumerate(time):
        stage = str(stages[i])
        force, moment = contact_wrench(model, data)
        press = max(0.0, -force[2])
        encoder = data.sensor("encoder").data[0] / (2 * np.pi)
        if i == start:
            encoder_start = encoder
        goal_phase = max(0.0, encoder - encoder_start) if i >= start else 0.0
        pulse = 0
        if start <= i < stop:
            turn = int(goal_phase)
            if turn > last_turn:
                pending.append((i + delay_steps, turn))
                last_turn = turn
            if pending and pending[0][0] <= i:
                _, pulse = pending.popleft()
            if name.endswith("_adaptive") and i > start:
                applied_phase = tracker.update(local[i], pulse)
            else:
                applied_phase = local[i] / period
        xy = planar_path("R", np.array([applied_phase]), radius)[0]
        phase = np.array([applied_phase % 1])
        envelope = target_force[i] / base
        orientation = CONTACT_ORIENTATION * Rotation.from_rotvec(
            interp(cycle, phase)[0, 6:] * envelope, degrees=True)
        lateral_ref = interp(swing, phase)[0] * motion["lateral_rms_N"] * envelope

        filtered_force += (press - filtered_force) * STEP / 0.020
        depth += np.clip(0.006 * (target_force[i] - filtered_force), -0.025, 0.025) * STEP
        depth = np.clip(depth, -CLEARANCE, 0.008)
        if stage == "approach":
            depth = -CLEARANCE * max(0.0, 1 - local[i] / settings["approach_s"])
        elif stage == "clear":
            depth = max(-CLEARANCE, depth - 0.025 * STEP)
        position = center + [*xy, -CLEARANCE - depth]
        data.ctrl[:6] = position_target(model, ik, position, orientation)
        data.ctrl[6] = (2 * np.pi / period) / (
            1 + drift * np.clip((i - start) / max(1, stop - start - 1), 0, 1))
        data.qfrc_applied[:6] = data.qfrc_bias[:6]
        actual = data.site("tcp").xpos - center
        actual_orientation = Rotation.from_matrix(data.site("tcp").xmat.reshape(3, 3))
        angle_error = np.rad2deg((orientation * actual_orientation.inv()).magnitude())
        trace.append((t, stage, applied_phase, goal_phase, pulse, target_force[i], press,
                      *(xy * 1000), *(actual * 1000), *force[:2], *moment, *lateral_ref, angle_error))
        mj.mj_step(model, data)
        mj.mj_forward(model, data)

    numeric_trace = np.array([row[2:] for row in trace])
    if not np.isfinite(numeric_trace).all() or np.max(np.abs(numeric_trace[:, 4])) > 25:
        raise RuntimeError(f"Invalid contact result for {name}")
    return trace, summarize(name, numeric_trace, start, stop, radius)


def summarize(name, values, start, stop, radius):
    loaded = values[start:stop]
    phase_error = loaded[:, 0] - loaded[:, 1]
    command_xy = loaded[:, 5:7]
    actual_xy = loaded[:, 7:9]
    reference_xy = planar_path("R", loaded[:, 1], radius) * 1000
    lateral = loaded[:, 10:12]
    return {
        "case": name,
        "normal_rmse_N": rms(loaded[:, 3] - loaded[:, 4]),
        "peak_normal_N": max(values[:, 4]),
        "final_normal_N": values[-1, 4],
        "loaded_below_0_1_N_fraction": np.mean(loaded[:, 4] < 0.1),
        "commanded_path_tracking_rmse_mm": rms(np.linalg.norm(actual_xy - command_xy, axis=1)),
        "encoder_path_rmse_mm": rms(np.linalg.norm(actual_xy - reference_xy, axis=1)),
        "wrapped_phase_rmse_deg": rms(((phase_error + 0.5) % 1 - 0.5) * 360),
        "final_unwrapped_phase_error_deg": phase_error[-1] * 360,
        "lateral_template_rmse_per_axis_N": rms(lateral - loaded[:, 15:17]),
        "Fx_peak_N": max(lateral[:, 0]),
        "Fx_trough_N": min(lateral[:, 0]),
        "Fy_peak_N": max(lateral[:, 1]),
        "Fy_trough_N": min(lateral[:, 1]),
        "orientation_rmse_deg": rms(loaded[:, 17]),
        "encoder_pulses": np.count_nonzero(loaded[:, 2]),
    }


def plot_drift(output, traces, radius):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
    for policy, trace in traces.items():
        time = np.array([row[0] for row in trace])
        values = np.array([row[2:] for row in trace])
        loaded = np.array([row[1] == "loaded" for row in trace])
        phase_error = (values[:, 0] - values[:, 1]) * 360
        encoder_xy = planar_path("R", values[:, 1], radius) * 1000
        path_error = np.linalg.norm(values[:, 7:9] - encoder_xy, axis=1)
        axes[0].plot(time, values[:, 4], label=policy, linewidth=1)
        axes[1].plot(time[loaded], phase_error[loaded], label=policy)
        axes[2].plot(time[loaded], path_error[loaded], label=policy)
    axes[0].plot(time, values[:, 3], "k--", label="Target", linewidth=1)
    axes[0].set_ylabel("Normal force (N)")
    axes[1].set_ylabel("Cumulative phase error (°)")
    axes[2].set_ylabel("Encoder path error (mm)")
    axes[2].set_xlabel("Time (s)")
    for ax in axes:
        ax.axvspan(time[loaded][0], time[loaded][-1], color="0.85", alpha=0.25)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left")
    fig.suptitle("FR5 kneading · changing pace")
    fig.savefig(output, dpi=155)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(args.config.read_text())
    model, scene, seed, center = build_model(config["contact"])
    templates = get_templates(TEMPLATES)["R"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fr5_sim_", dir=output.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        results = []
        drift_traces = {}
        for name in CASES:
            trace, metrics = run_case(model, seed, center, config, templates, name)
            sampled = (row for index, row in enumerate(trace)
                       if index % EXPORT_STRIDE == 0 or row[4] or index == len(trace) - 1)
            write_csv(stage / f"R_{name}.csv", TRACE_COLUMNS, sampled)
            results.append(metrics)
            if name.startswith("drift"):
                drift_traces[name.removeprefix("drift_").title()] = trace
        plot_drift(stage / "R_变速对照.png", drift_traces, config["motions"]["R"]["path_size_m"])
        write_csv(stage / "指标.csv", list(results[0]), (row.values() for row in results))
        (stage / "scene.xml").write_text(scene)
        inputs = [URDF, SEED, args.config, Path(__file__), HERE / "run_contact_sim.py",
                  *sorted(TEMPLATES.glob("*.csv"))]
        metadata = {"mujoco": mj.__version__, "numpy": np.__version__, "step_s": STEP,
                    "trace_interval_s": STEP * EXPORT_STRIDE, "trace_keeps_all_pulses": True,
                    "robot_urdf": str(URDF.relative_to(REPO)),
                    "initial_tool_center_m": center.tolist(), "tool_radius_m": TOOL_RADIUS,
                    "config": config, "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                         for p in inputs}}
        (stage / "运行信息.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
        stage.rename(output)
    print(output)


if __name__ == "__main__":
    main()
