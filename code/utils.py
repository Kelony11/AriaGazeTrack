# Homework 5: Head Orientation and Eye Gaze with Project Aria
# ECE 16:332:571 Virtual Reality Technology
# Spring 2026
# Rutgers University
#
# Do not modify this file

import sys
import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.spatial.transform import Rotation as ScipyRotation

from projectaria_tools.core.stream_id import StreamId
from projectaria_tools.core import data_provider
from projectaria_tools.projects.adt import (
    AriaDigitalTwinDataProvider,
    AriaDigitalTwinDataPathsProvider,
)


def quat_from_axis_angle(axis, angle):
    # Create unit quaternion from rotation axis and angle (radians)
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-5:
        return np.array([1.0, 0.0, 0.0, 0.0])
    half = angle / 2.0
    real_part = np.cos(half)
    imaginary_part = np.sin(half) * axis / n
    return np.array([real_part, imaginary_part[0], imaginary_part[1], imaginary_part[2]])

def quat_multiply(q1, q2):
    # Quaternion multiplication q1 * q2
    # Convention: [w, x, y, z]
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

def quat_conjugate(q):
    # Inverse for unit quaternions
    return np.array([q[0], -q[1], -q[2], -q[3]])

def quat_normalize(q):
    # Normalize quaternion to unit length
    return q / np.linalg.norm(q)

def quat_to_euler(q):
    # Convert quaternion [w,x,y,z] to Euler angles (yaw, pitch, roll) in degrees
    # By default, the scalar-last order is assumed
    return ScipyRotation.from_quat([q[1], q[2], q[3], q[0]]).as_euler('YXZ', degrees=True)

def quat_rotate(q, v):
    # Rotate 3-vector v by unit quaternion q via q * [0,v] * q^{-1}
    qv = np.array([0.0, v[0], v[1], v[2]])
    return quat_multiply(q, quat_multiply(qv, quat_conjugate(q)))[1:]


def _load_raw_imu_stream(provider, stream_name):
    stream_id = StreamId(stream_name)
    label = provider.get_label_from_stream_id(stream_id)

    timestamps, raw_accels, raw_gyros = [], [], []
    for i in range(provider.get_num_data(stream_id)):
        d = provider.get_imu_data_by_index(stream_id, i)
        timestamps.append(d.capture_timestamp_ns / 1e9)
        raw_accels.append(d.accel_msec2)
        raw_gyros.append(d.gyro_radsec)
    return np.array(timestamps), np.array(raw_accels), np.array(raw_gyros)


def _load_imu_stream(provider, stream_name):
    stream_id = StreamId(stream_name)
    label = provider.get_label_from_stream_id(stream_id)

    # R_imu_to_cpf: transformation from IMU frame to Central Pupil Frame (CPF) 
    R_imu_to_cpf = provider.get_device_calibration().get_transform_cpf_sensor(label).to_matrix()[:3, :3]

    R = R_imu_to_cpf

    timestamps, raw_accels, raw_gyros = _load_raw_imu_stream(provider, stream_name)
    accels = raw_accels @ R.T # equivalent to (R @ raw_accels.T).T
    gyros = raw_gyros @ R.T   # equivalent to (R @ raw_gyros.T).T
    return np.array(timestamps), np.array(accels), np.array(gyros)


def load_imu_data(sequence_path):
    # Load IMU data from the VRS file (right IMU, stream name 1202-1)
    # Use the first sample's timestamp as the initial time

    provider = data_provider.create_vrs_data_provider(str(Path(sequence_path) / "video.vrs"))
    t, a, g = _load_imu_stream(provider, "1202-1")
    t0_abs = t[0]
    t = t - t0_abs
    return t, a, g, t0_abs


def load_ground_truth_quats(sequence_path, imu_t0_abs):
    # Load ground-truth device orientations from the ADT dataset
    # Timestamps are relative to imu_t0_abs
    # The returned quaternions are relative to the first GT sample

    paths = AriaDigitalTwinDataPathsProvider(sequence_path)
    gt = AriaDigitalTwinDataProvider(paths.get_datapaths())
    gt_start_ns = gt.get_start_time_ns()
    gt_end_ns = gt.get_end_time_ns()
    img_ts = gt.get_aria_device_capture_timestamps_ns(StreamId("214-1"))

    provider = data_provider.create_vrs_data_provider(str(Path(sequence_path) / "video.vrs"))
    R_device_cpf = provider.get_device_calibration().get_transform_device_cpf().to_matrix()[:3, :3]

    rotations, ts = [], []
    for ts_ns in img_ts:
        if ts_ns < gt_start_ns or ts_ns > gt_end_ns:
            continue
        pose = gt.get_aria_3d_pose_by_timestamp_ns(ts_ns)
        if pose.is_valid():
            R_scene_device = pose.data().transform_scene_device.to_matrix()[:3, :3]
            R_scene_std = R_scene_device @ R_device_cpf 
            rotations.append(R_scene_std)
            ts.append(ts_ns / 1e9)

    gt_ts = np.array(ts) - imu_t0_abs
    R0_inv = rotations[0].T
    gt_quats = []
    for R in rotations:
        R_rel = R0_inv @ R
        xyzw = ScipyRotation.from_matrix(R_rel).as_quat()
        gt_quats.append(np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]]))

    print(f"Start at t={gt_ts[0]:.1f}s")

    return gt_ts, gt_quats


def load_gyro_calibration(sequence_path, stream_name="1202-1"):
    # Load the gyro calibration (bias and rectification matrix) for the IMU from
    # the online calibration file

    provider = data_provider.create_vrs_data_provider(str(Path(sequence_path) / "video.vrs"))
    if not provider:
        return np.zeros(3), np.eye(3)

    stream_id = StreamId(stream_name)
    label = provider.get_label_from_stream_id(stream_id)
    R_imu_to_cpf = provider.get_device_calibration().get_transform_cpf_sensor(label).to_matrix()[:3, :3]
    R = R_imu_to_cpf

    calib = Path(sequence_path) / "mps" / "slam" / "online_calibration.jsonl"
    if calib.exists():
        record = json.loads(calib.read_text().splitlines()[0])
        for imu in record["ImuCalibrations"]:
            if imu["Label"] == label:
                b_sensor = np.array(imu["Gyroscope"]["Bias"]["Offset"])
                M_sensor = np.array(imu["Gyroscope"]["Model"]["RectificationMatrix"])

                # Transform to Standard frame:
                bias = R @ b_sensor
                rect_matrix = R @ np.linalg.inv(M_sensor) @ np.linalg.inv(R)
                return bias, rect_matrix

    return np.zeros(3), np.eye(3)


def plot_raw_imu(timestamps, accel_data, gyro_data):
    # Plot the raw accelerometer and gyroscope data
    COLORS = ["red", "green", "blue"]
    fig, (ax1, ax2) = plt.subplots(2, 1)
    for i, name in enumerate(['X', 'Y', 'Z']):
        ax1.plot(timestamps, accel_data[:, i], color=COLORS[i], lw=0.8, label=name)
        ax2.plot(timestamps, gyro_data[:, i], color=COLORS[i], lw=0.8, label=name)
    ax1.set(ylabel="Acceleration (m/s^2)", title="Raw Accelerometer Data")
    ax2.set(ylabel="Angular Velocity (rad/s)", title="Raw Gyroscope Data", xlabel="Time (s)")
    for ax in (ax1, ax2):
        ax.legend(loc=1)
        ax.grid(True)
    plt.tight_layout()
    plt.savefig("hw5_raw_sensors.png", dpi=300)
    plt.close()
    print("Saved: hw5_raw_sensors.png")


def compare_all_orientations(timestamps, results_dict, gt_ts, gt_quats):
    # Overlay Euler angles for all methods on one plot, 
    # then plot geodesic error vs ground truth for each method

    # All error comparisons use orientation changes relative to the first ground-truth sample

    # results_dict is a dictionary with the following format: {label_str : (eulers [N×3], quats [N])}
    # All quats are relative to each method's own t=0

    COLORS = ["red", "green"]

    # Find the index of the first GT sample in the IMU timeline
    gt0_idx = min(int(np.searchsorted(timestamps, gt_ts[0])), len(timestamps) - 1)

    euler_labels = ["Yaw", "Pitch", "Roll"]

    # Euler angle overlay
    fig, axes = plt.subplots(3, 1, sharex=True)
    axes[0].set_title("Orientation in Euler Coordinates (relative to first IMU sample)")
    axes[2].set_xlabel("Time (s)")
    for ax, name in zip(axes, euler_labels):
        ax.set_ylabel(f"{name} (degrees)"); ax.grid(True)

    for (name, (eulers, _)), color in zip(results_dict.items(), COLORS):
        for ax, i in zip(axes, range(3)):
            ax.plot(timestamps, eulers[:, i], color=color, lw=0.8, label=name)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("hw5_orientation.png", dpi=300)
    plt.close()
    print("  Saved: hw5_orientation.png")

    # Plot geodesic error vs GT
    # error[i] = angle between q_change_est[i] and q_change_gt[i], where
    # q_change_*[i] is the rotation from the first GT sample to sample i.
    fig, ax = plt.subplots(figsize=(8, 4))
    for (name, (_, quats)), color in zip(results_dict.items(), COLORS):
        q_ref_inv = quat_conjugate(quats[gt0_idx])
        errors = []
        for t_gt, q_gt in zip(gt_ts, gt_quats):
            # Find the index of the current GT sample at time t_gt in the IMU timeline
            idx = min(int(np.searchsorted(timestamps, t_gt)), len(timestamps) - 1)
            q_diff = quat_multiply(quat_multiply(q_ref_inv, quats[idx]),
                                   quat_conjugate(q_gt))
            errors.append(np.degrees(2.0 * np.arccos(np.clip(abs(q_diff[0]), 0., 1.))))
        errors = np.array(errors)
        ax.plot(gt_ts, errors, color=color, lw=1., label=f"{name}")
        print(f"  {name}:  mean error = {errors.mean():.2f}°")

    ax.set(xlabel="Time (s)", ylabel="Angular Error (degree)", title="Orientation Error vs. Ground Truth")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("hw5_error.png", dpi=300)
    plt.close()
    print("  Saved: hw5_error.png")
