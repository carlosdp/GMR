import argparse
import pathlib
import os
import time

import numpy as np
import torch

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting import KinematicsModel
from general_motion_retargeting.utils.smpl import (
    load_smplx_file,
    get_smplx_data_offline_fast,
)

from rich import print

if __name__ == "__main__":
    HERE = pathlib.Path(__file__).parent

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smplx_file",
        help="SMPLX motion file to load.",
        type=str,
        # required=True,
        default="/home/yanjieze/projects/g1_wbc/GMR/motion_data/ACCAD/Male1General_c3d/General_A1_-_Stand_stageii.npz",
        # default="/home/yanjieze/projects/g1_wbc/GMR/motion_data/ACCAD/Male2MartialArtsKicks_c3d/G8_-__roundhouse_left_stageii.npz"
        # default="/home/yanjieze/projects/g1_wbc/TWIST-dev/motion_data/AMASS/KIT_572_dance_chacha11_stageii.npz"
        # default="/home/yanjieze/projects/g1_wbc/GMR/motion_data/ACCAD/Male2MartialArtsPunches_c3d/E1_-__Jab_left_stageii.npz",
        # default="/home/yanjieze/projects/g1_wbc/GMR/motion_data/ACCAD/Male1Running_c3d/Run_C24_-_quick_side_step_left_stageii.npz",
    )

    parser.add_argument(
        "--robot",
        choices=[
            "unitree_g1",
            "unitree_g1_with_hands",
            "unitree_h1",
            "unitree_h1_2",
            "booster_t1",
            "booster_t1_29dof",
            "stanford_toddy",
            "fourier_n1",
            "engineai_pm01",
            "kuavo_s45",
            "hightorque_hi",
            "galaxea_r1pro",
            "berkeley_humanoid_lite",
            "booster_k1",
            "pnd_adam_lite",
            "openlong",
        ],
        default="openlong",
    )

    parser.add_argument(
        "--save_path",
        default=None,
        help="Path to save the robot motion.",
    )

    parser.add_argument(
        "--loop",
        default=False,
        action="store_true",
        help="Loop the motion.",
    )

    parser.add_argument(
        "--record_video",
        default=False,
        action="store_true",
        help="Record the video.",
    )

    parser.add_argument(
        "--rate_limit",
        default=False,
        action="store_true",
        help="Limit the rate of the retargeted robot motion to keep the same as the human motion.",
    )

    parser.add_argument(
        "--headless",
        default=False,
        action="store_true",
        help="Run the retargeting in headless mode.",
    )

    args = parser.parse_args()

    SMPLX_FOLDER = HERE / ".." / "assets" / "body_models"

    # Load SMPLX trajectory
    smplx_data, body_model, smplx_output, actual_human_height = load_smplx_file(
        args.smplx_file, SMPLX_FOLDER
    )

    # align fps
    tgt_fps = 30
    smplx_data_frames, aligned_fps = get_smplx_data_offline_fast(
        smplx_data, body_model, smplx_output, tgt_fps=tgt_fps
    )

    # Initialize the retargeting system
    retarget = GMR(
        actual_human_height=actual_human_height,
        src_human="smplx",
        tgt_robot=args.robot,
    )

    if not args.headless:
        robot_motion_viewer = RobotMotionViewer(
            robot_type=args.robot,
            motion_fps=aligned_fps,
            transparent_robot=0,
            record_video=args.record_video,
            video_path=f"videos/{args.robot}_{args.smplx_file.split('/')[-1].split('.')[0]}.mp4",
        )

    curr_frame = 0
    # FPS measurement variables
    fps_counter = 0
    fps_start_time = time.time()
    fps_display_interval = 2.0  # Display FPS every 2 seconds

    if args.save_path is not None:
        save_dir = os.path.dirname(args.save_path)
        if save_dir:  # Only create directory if it's not empty
            os.makedirs(save_dir, exist_ok=True)
        qpos_list = []

    # Start the viewer
    i = 0

    while True:
        if args.loop:
            i = (i + 1) % len(smplx_data_frames)
        else:
            i += 1
            if i >= len(smplx_data_frames):
                break

        # FPS measurement
        fps_counter += 1
        current_time = time.time()
        if current_time - fps_start_time >= fps_display_interval:
            actual_fps = fps_counter / (current_time - fps_start_time)
            print(f"Actual rendering FPS: {actual_fps:.2f}")
            fps_counter = 0
            fps_start_time = current_time

        # Update task targets.
        smplx_data = smplx_data_frames[i]

        # retarget
        qpos = retarget.retarget(smplx_data)

        # visualize
        if not args.headless:
            robot_motion_viewer.step(
                root_pos=qpos[:3],
                root_rot=qpos[3:7],
                dof_pos=qpos[7:],
                human_motion_data=retarget.scaled_human_data,
                # human_motion_data=smplx_data,
                human_pos_offset=np.array([0.0, 0.0, 0.0]),
                show_human_body_name=False,
                rate_limit=args.rate_limit,
            )
        if args.save_path is not None:
            qpos_list.append(qpos)

    if args.save_path is not None:
        import numpy as np

        # Extract raw arrays from qpos_list
        root_pos = np.array([qpos[:3] for qpos in qpos_list], dtype=np.float32)
        root_rot_wxyz = np.array([qpos[3:7] for qpos in qpos_list], dtype=np.float32)
        # Convert to xyzw for FK (KinematicsModel expects xyzw)
        root_rot_xyzw = root_rot_wxyz[:, [1, 2, 3, 0]]
        dof_pos = np.array([qpos[7:] for qpos in qpos_list], dtype=np.float32)

        # Bake ground alignment: shift root z so the lowest body point is on z=0
        try:
            device = torch.device("cpu")
            kinematics_model = KinematicsModel(retarget.xml_file, device=device)
            body_pos, _ = kinematics_model.forward_kinematics(
                torch.from_numpy(root_pos).to(device=device, dtype=torch.float),
                torch.from_numpy(root_rot_xyzw).to(device=device, dtype=torch.float),
                torch.from_numpy(dof_pos).to(device=device, dtype=torch.float),
            )
            # Prefer foot/toe/ankle links for ground reference; fallback to all bodies
            body_names = kinematics_model.body_names
            foot_indices = [
                i
                for i, n in enumerate(body_names)
                if (
                    ("foot" in n.lower())
                    or ("toe" in n.lower())
                    or ("ankle" in n.lower())
                )
            ]
            if len(foot_indices) > 0:
                z_vals = body_pos[:, foot_indices, 2]
            else:
                z_vals = body_pos[..., 2]
            lowest_per_frame = torch.min(z_vals, dim=1).values.detach().cpu().numpy()
            ground_clearance = 0.01  # 1 cm clearance to avoid sinking meshes
            root_pos[:, 2] = root_pos[:, 2] - lowest_per_frame + ground_clearance
        except Exception as e:
            print(f"Ground align failed (saving without): {e}")

        # Convert rotation to xyzw for portable on-disk format
        root_rot = root_rot_xyzw

        local_body_pos = None
        body_names = None

        payload = {
            "fps": np.float32(aligned_fps),
            "root_pos": root_pos,  # (N,3)
            "root_rot": root_rot,  # (N,4) xyzw
            "dof_pos": dof_pos,  # (N,M)
        }
        # Only include optional fields if present
        if local_body_pos is not None:
            payload["local_body_pos"] = np.asarray(local_body_pos, dtype=np.float32)
        if body_names is not None:
            payload["link_body_list"] = np.asarray(
                body_names, dtype="U"
            )  # array of strings

        # Tip: ensure the path ends with .npz
        if not args.save_path.endswith(".npz"):
            args.save_path = args.save_path + ".npz"

        np.savez_compressed(
            args.save_path,
            fps=np.float32(aligned_fps),
            root_pos=root_pos,
            root_rot=root_rot,
            dof_pos=dof_pos,
        )
        print(f"Saved NPZ to {args.save_path}")

    if not args.headless:
        robot_motion_viewer.close()
