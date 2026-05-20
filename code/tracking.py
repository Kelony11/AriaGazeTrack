# Homework 5: 3-DoF Orientation Tracking
# ECE 16:332:571 Virtual Reality Technology
# Spring 2026
# Rutgers University
#
# Usage: python hw5_tracking.py <path_to_adt_sequence_folder>

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
from code.utils import *

def raw_integration(timestamps, gyro_data):
    # Integrate raw gyroscope data with NO calibration
    # Start at identity q = [1, 0, 0, 0]

    q = np.array([1.0, 0.0, 0.0, 0.0])
    eulers = [np.zeros(3)]
    quats = [q.copy()]

    for i in range(1, len(timestamps)):
        # TODO: Implement raw gyroscope integration
        # see the homework instruction for details

        dt = timestamps[i] - timestamps[i - 1]
        omega = gyro_data[i]
        angle = np.linalg.norm(omega) * dt

        dq = quat_from_axis_angle(omega, angle)
        q = quat_multiply(q, dq)
        q = quat_normalize(q)

        eulers.append(quat_to_euler(q))
        quats.append(q.copy())

    return np.array(eulers), quats


def calibrated_integration(timestamps, accel_data, gyro_data, bias, rect_matrix):
    # Integrate using the full gyro calibration model
    # bias and rect_matrix are provided on the online calibration file

    gyro_cal   = (rect_matrix @ (gyro_data - bias).T).T

    q = np.array([1.0, 0.0, 0.0, 0.0])
    eulers = [np.zeros(3)]
    quats = [q.copy()]

    for i in range(1, len(timestamps)):
        # TODO: Implement calibrated gyroscope integration
        # see the homework instruction for details

        dt = timestamps[i] - timestamps[i - 1]
        omega = gyro_cal[i]
        angle = np.linalg.norm(omega) * dt

        dq = quat_from_axis_angle(omega, angle)
        q = quat_multiply(q, dq)
        q = quat_normalize(q)
                
        eulers.append(quat_to_euler(q))
        quats.append(q.copy())

    return np.array(eulers), quats


def main(sequence_path):
    print("Homework 5: 3-DOF Orientation Tracking")

    print("\nLoading IMU data:")
    timestamps, accel_data, gyro_data, t0_abs = load_imu_data(sequence_path)
    print(f"  {len(timestamps):,} samples over {timestamps[-1]:.1f} s")

    print("\nPart 1: Raw gyroscope integration:")
    eulers_raw, quats_raw = raw_integration(timestamps, gyro_data)

    print("\nPart 2: Calibrated gyroscope integration:")
    bias, rect_matrix = load_gyro_calibration(sequence_path)
    eulers_cal, quats_cal = calibrated_integration(timestamps, accel_data, gyro_data, bias, rect_matrix)

    print("\nPlotting raw sensor data:")
    plot_raw_imu(timestamps, accel_data, gyro_data)

    print("\nCompare with ground truth:")
    gt_ts, gt_quats = load_ground_truth_quats(sequence_path, t0_abs)

    compare_all_orientations(timestamps, {
        "Step 1.1: Raw (no calibration)": (eulers_raw, quats_raw),
        "Step 1.2: With Calibration": (eulers_cal, quats_cal),
        }, gt_ts, gt_quats)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python hw5_tracking.py <path_to_adt_sequence_folder>")
    else:
        main(sys.argv[1])
