import numpy as np
import smplx
import torch
from scipy.spatial.transform import Rotation as R
from smplx.joint_names import JOINT_NAMES
from scipy.interpolate import interp1d


def load_smpl_file(smpl_file):
    smpl_data = np.load(smpl_file, allow_pickle=True)
    return smpl_data


def load_smplx_file(smplx_file, smplx_body_model_path):
    smplx_data = np.load(smplx_file, allow_pickle=True)

    # Normalize keys across variants
    def pick(*names):
        for n in names:
            if n in smplx_data:
                return smplx_data[n]
        raise KeyError(f"None of {names} found in {smplx_file}")

    pose_body = pick("pose_body", "body_pose")  # (N, 63)
    root_orient = pick("root_orient", "global_orient")  # (N, 3)
    trans = pick("trans", "transl")  # (N, 3)
    betas = pick("betas")  # (B,) or (N, B)

    # Clean gender
    gender = pick("gender")
    if isinstance(gender, np.ndarray):
        gender = gender.item() if gender.shape == () else gender
    if isinstance(gender, bytes):
        gender = gender.decode("utf-8")
    gender = str(gender).strip().lower()
    if gender not in {"male", "female", "neutral"}:
        gender = "neutral"

    num_frames = pose_body.shape[0]
    num_betas = int(betas.shape[-1]) if betas.ndim >= 1 else 10

    body_model = smplx.create(
        smplx_body_model_path,
        model_type="smplx",
        gender=gender,
        use_pca=False,  # axis-angle hands
        num_betas=num_betas,  # match file
    )

    # Convert from right-handed Y-up (common for SMPL/AMASS exports) to Z-up expected by the pipeline
    # Rotate root orientation and translation by +90 degrees about X
    try:
        R_x90 = R.from_euler("x", 90, degrees=True)
        R_z180 = R.from_euler("z", 180, degrees=True)
        R_fix = R_z180 * R_x90  # Y-up -> Z-up, then yaw 180° in Z-up
        # Handle arbitrary leading dims robustly
        root_orient_shape = root_orient.shape
        root_orient = (
            (R_fix * R.from_rotvec(root_orient.reshape(-1, 3)))
            .as_rotvec()
            .reshape(root_orient_shape)
        )
        trans_shape = trans.shape
        trans = (R_fix.as_matrix() @ trans.reshape(-1, 3).T).T.reshape(trans_shape)
    except Exception:
        # If anything goes wrong, fall back to original values
        pass

    # Make all tensors batch-consistent
    betas_t = torch.as_tensor(betas, dtype=torch.float32)
    if betas_t.ndim == 1:  # (B,)
        betas_t = betas_t.unsqueeze(0)  # (1,B)
    if betas_t.shape[0] == 1 and num_frames > 1:
        betas_t = betas_t.repeat(num_frames, 1)  # (N,B)

    # Expression coefficients: use file if present, otherwise zeros with correct dim
    # Determine expected number of expression coefficients from the model if available
    num_expression = getattr(body_model, "num_expression_coeffs", 10)
    expression_np = None
    for key in ("expression", "exp", "expr", "exprs"):
        if key in smplx_data:
            expression_np = smplx_data[key]
            break
    if expression_np is None:
        expression_t = torch.zeros(num_frames, num_expression, dtype=torch.float32)
    else:
        expression_t = torch.as_tensor(expression_np, dtype=torch.float32)
        if expression_t.ndim == 1:  # (E,)
            expression_t = expression_t.unsqueeze(0)  # (1,E)
        if expression_t.shape[0] == 1 and num_frames > 1:
            expression_t = expression_t.repeat(num_frames, 1)  # (N,E)
        # If expression has per-frame but wrong length, pad/crop to model's expected dim
        if expression_t.shape[1] != num_expression:
            if expression_t.shape[1] < num_expression:
                pad = torch.zeros(
                    expression_t.shape[0],
                    num_expression - expression_t.shape[1],
                    dtype=expression_t.dtype,
                )
                expression_t = torch.cat([expression_t, pad], dim=1)
            else:
                expression_t = expression_t[:, :num_expression]

    smplx_output = body_model(
        betas=betas_t,
        expression=expression_t,
        global_orient=torch.as_tensor(root_orient, dtype=torch.float32),  # (N,3)
        body_pose=torch.as_tensor(pose_body, dtype=torch.float32),  # (N,63)
        transl=torch.as_tensor(trans, dtype=torch.float32),  # (N,3)
        left_hand_pose=torch.zeros(num_frames, 45, dtype=torch.float32),
        right_hand_pose=torch.zeros(num_frames, 45, dtype=torch.float32),
        jaw_pose=torch.zeros(num_frames, 3, dtype=torch.float32),
        leye_pose=torch.zeros(num_frames, 3, dtype=torch.float32),
        reye_pose=torch.zeros(num_frames, 3, dtype=torch.float32),
        return_full_pose=True,
    )

    # simple height heuristic from beta[0]
    beta0 = betas[0] if betas.ndim == 1 else betas[0, 0]
    human_height = 1.66 + 0.1 * float(beta0)

    return smplx_data, body_model, smplx_output, human_height


def get_smplx_data(smplx_data, body_model, smplx_output, curr_frame):
    """
    Must return a dictionary with the following structure:
    {
        "Hips": (position, orientation),
        "Spine": (position, orientation),
        ...
    }
    """
    global_orient = smplx_output.global_orient[curr_frame].squeeze()
    full_body_pose = smplx_output.full_pose[curr_frame].reshape(-1, 3)
    joints = smplx_output.joints[curr_frame].detach().numpy().squeeze()
    joint_names = JOINT_NAMES[: len(body_model.parents)]
    parents = body_model.parents

    result = {}
    joint_orientations = []
    for i, joint_name in enumerate(joint_names):
        if i == 0:
            rot = R.from_rotvec(global_orient)
        else:
            rot = joint_orientations[parents[i]] * R.from_rotvec(
                full_body_pose[i].squeeze()
            )
        joint_orientations.append(rot)
        result[joint_name] = (joints[i], rot.as_quat(scalar_first=True))

    return result


def slerp(rot1, rot2, t):
    """Spherical linear interpolation between two rotations."""
    # Convert to quaternions
    q1 = rot1.as_quat()
    q2 = rot2.as_quat()

    # Normalize quaternions
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)

    # Compute dot product
    dot = np.sum(q1 * q2)

    # If the dot product is negative, slerp won't take the shorter path
    if dot < 0.0:
        q2 = -q2
        dot = -dot

    # If the inputs are too close, linearly interpolate
    if dot > 0.9995:
        return R.from_quat(q1 + t * (q2 - q1))

    # Perform SLERP
    theta_0 = np.arccos(dot)
    theta = theta_0 * t
    sin_theta = np.sin(theta)
    sin_theta_0 = np.sin(theta_0)

    s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    q = s0 * q1 + s1 * q2

    return R.from_quat(q)


def get_smplx_data_offline_fast(smplx_data, body_model, smplx_output, tgt_fps=30):
    """
    Must return a dictionary with the following structure:
    {
        "Hips": (position, orientation),
        "Spine": (position, orientation),
        ...
    }
    """
    src_fps = smplx_data["fps"].item()
    frame_skip = int(src_fps / tgt_fps)
    num_frames = smplx_data["body_pose"].shape[0]
    global_orient = smplx_output.global_orient.squeeze()
    full_body_pose = smplx_output.full_pose.reshape(num_frames, -1, 3)
    joints = smplx_output.joints.detach().numpy().squeeze()
    joint_names = JOINT_NAMES[: len(body_model.parents)]
    parents = body_model.parents

    if tgt_fps < src_fps:
        # perform fps alignment with proper interpolation
        new_num_frames = num_frames // frame_skip

        # Create time points for interpolation
        original_time = np.arange(num_frames)
        target_time = np.linspace(0, num_frames - 1, new_num_frames)

        # Interpolate global orientation using SLERP
        global_orient_interp = []
        for i in range(len(target_time)):
            t = target_time[i]
            idx1 = int(np.floor(t))
            idx2 = min(idx1 + 1, num_frames - 1)
            alpha = t - idx1

            rot1 = R.from_rotvec(global_orient[idx1])
            rot2 = R.from_rotvec(global_orient[idx2])
            interp_rot = slerp(rot1, rot2, alpha)
            global_orient_interp.append(interp_rot.as_rotvec())
        global_orient = np.stack(global_orient_interp, axis=0)

        # Interpolate full body pose using SLERP
        full_body_pose_interp = []
        for i in range(full_body_pose.shape[1]):  # For each joint
            joint_rots = []
            for j in range(len(target_time)):
                t = target_time[j]
                idx1 = int(np.floor(t))
                idx2 = min(idx1 + 1, num_frames - 1)
                alpha = t - idx1

                rot1 = R.from_rotvec(full_body_pose[idx1, i])
                rot2 = R.from_rotvec(full_body_pose[idx2, i])
                interp_rot = slerp(rot1, rot2, alpha)
                joint_rots.append(interp_rot.as_rotvec())
            full_body_pose_interp.append(np.stack(joint_rots, axis=0))
        full_body_pose = np.stack(full_body_pose_interp, axis=1)

        # Interpolate joint positions using linear interpolation
        joints_interp = []
        for i in range(joints.shape[1]):  # For each joint
            for j in range(3):  # For each coordinate
                interp_func = interp1d(original_time, joints[:, i, j], kind="linear")
                joints_interp.append(interp_func(target_time))
        joints = np.stack(joints_interp, axis=1).reshape(new_num_frames, -1, 3)

        aligned_fps = len(global_orient) / num_frames * src_fps
    else:
        aligned_fps = tgt_fps

    smplx_data_frames = []
    for curr_frame in range(len(global_orient)):
        result = {}
        single_global_orient = global_orient[curr_frame]
        single_full_body_pose = full_body_pose[curr_frame]
        single_joints = joints[curr_frame]
        joint_orientations = []
        for i, joint_name in enumerate(joint_names):
            if i == 0:
                rot = R.from_rotvec(single_global_orient)
            else:
                rot = joint_orientations[parents[i]] * R.from_rotvec(
                    single_full_body_pose[i].squeeze()
                )
            joint_orientations.append(rot)
            result[joint_name] = (single_joints[i], rot.as_quat(scalar_first=True))

        smplx_data_frames.append(result)

    return smplx_data_frames, aligned_fps
