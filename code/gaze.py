# Homework 5: Eye Gaze Projection with Aria Dataset
# ECE 16:332:571 Virtual Reality Technology
# Spring 2026
# Rutgers University
#
# Usage: python hw5_gaze.py <path_to_adt_sequence_folder>

import os
import sys

import cv2
import numpy as np

from projectaria_tools.core import data_provider
from projectaria_tools.core.stream_id import StreamId
from projectaria_tools.projects.adt import (
    AriaDigitalTwinDataPathsProvider,
    AriaDigitalTwinDataProvider,
)

def image_dt_to_bgr(image_dt):
    """ Converts Aria image formats to an OpenCV BGR frame """
    img_data = image_dt.data() if callable(image_dt.data) else image_dt.data
    frame = np.copy(img_data.to_numpy_array())
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return frame


def make_output_dir(dirname):
    os.makedirs(dirname, exist_ok=True)
    return dirname


def project_gaze_onto_video(sequence_path: str, max_frames=100):
    paths_provider = AriaDigitalTwinDataPathsProvider(sequence_path)
    data_paths = paths_provider.get_datapaths()
    adt_provider = AriaDigitalTwinDataProvider(data_paths)

    # Initialize data provider targeting the VRS file
    vrs_provider = data_provider.create_vrs_data_provider(data_paths.aria_vrs_filepath)
    device_calibration = vrs_provider.get_device_calibration()

    # Get intrinsic camera calibration
    camera_calibration = device_calibration.get_camera_calib("camera-rgb")

    # TODO 3: Obtain the transformations connecting CPF and the RGB Camera (sensor)
    T_sensor_to_cpf = device_calibration.get_transform_cpf_sensor("camera-rgb").to_matrix()
    T_cpf_to_sensor = np.linalg.inv(T_sensor_to_cpf)

    output_dir = make_output_dir("gaze_frames")
    exported = 0

    rgb_stream_id = StreamId("214-1")
    start_time_ns = adt_provider.get_start_time_ns()
    end_time_ns = adt_provider.get_end_time_ns()
    sample_hz = 10
    step_ns = int(1e9 / sample_hz)

    frame_idx = 0
    current_time_ns = start_time_ns

    while current_time_ns <= end_time_ns and frame_idx < max_frames:
        image_dt = adt_provider.get_aria_image_by_timestamp_ns(current_time_ns, rgb_stream_id)
        eye_gaze_dt = adt_provider.get_eyegaze_by_timestamp_ns(current_time_ns)

        if image_dt is not None and image_dt.is_valid() and eye_gaze_dt is not None and eye_gaze_dt.is_valid():
            # Convert raw frame to CV2 BGR
            frame = image_dt_to_bgr(image_dt)

            eye_gaze = eye_gaze_dt.data() if callable(eye_gaze_dt.data) else eye_gaze_dt.data
            yaw = eye_gaze.yaw
            pitch = eye_gaze.pitch

            # TODO 1: Convert Eye Gaze into a 3D unit ray in the CPF
            # Hint: Use np.tan(). Don't forget to normalize.
            gaze_dir_cpf = np.array([
                np.tan(yaw),
                np.tan(pitch),
                1.0
            ])

            gaze_dir_cpf = gaze_dir_cpf / np.linalg.norm(gaze_dir_cpf)
            
            # TODO 2: Create a 3D Gaze Point using the depth from the eye gaze
            # Handle the case where depth is 0 by defaulting to 1.0
            depth = eye_gaze.depth if eye_gaze.depth > 0 else 1.0
            gaze_point_cpf = gaze_dir_cpf * depth

            # TODO 3: Translate the coordinate from the CPF frame to the RGB Camera Frame
            # Remember to use homogeneous coordinates for matrix multiplication
            point_h = np.append(gaze_point_cpf, 1.0)   # make it 4D
            point_cam_h = T_cpf_to_sensor @ point_h
            gaze_point_camera = point_cam_h[:3]

            pixel = camera_calibration.project(gaze_point_camera)

            if pixel is not None:
                x, y = int(pixel[0]), int(pixel[1])
                cv2.circle(frame, center=(x, y), radius=18, color=(0, 0, 255), thickness=3)
                cv2.circle(frame, center=(x, y), radius=4, color=(0, 0, 255), thickness=-1)

            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            out_path = os.path.join(output_dir, f"frame_{frame_idx:04d}.jpg")
            cv2.imwrite(out_path, frame)
            exported += 1
            frame_idx += 1

        current_time_ns += step_ns

    print(f"Saved {exported} gaze frames to {output_dir}/")

def main(sequence_path):
    project_gaze_onto_video(sequence_path)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python hw5_gaze.py <path_to_adt_sequence_folder>")
    else:
        main(sys.argv[1])
