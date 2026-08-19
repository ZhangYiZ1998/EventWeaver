from typing import Optional, Dict, Union,NewType
import os
import os.path as osp

import pickle

import numpy as np
import torch.nn.functional as F
import torch
import torch.nn as nn
Tensor = NewType('Tensor', torch.Tensor)
Array = NewType('Array', np.ndarray)
def to_tensor(
        array: Union[Array, Tensor], dtype=torch.float32
) -> Tensor:
    """Convert an array-like object to a PyTorch tensor.

    Args:
        array: NumPy array or tensor of arbitrary shape.
        dtype: Dtype used only when constructing a new tensor.

    Returns:
        ``array`` unchanged when it is already a tensor; otherwise a new CPU
        tensor with the requested dtype.
    """
    if torch.is_tensor(array):
        return array
    else:
        return torch.tensor(array, dtype=dtype)


class Struct(object):
    def __init__(self, **kwargs):
        for key, val in kwargs.items():
            setattr(self, key, val)


def to_np(array, dtype=np.float32):
    """Convert dense or SciPy-sparse model data to a NumPy array.

    Args:
        array: Array-like or SciPy sparse value of arbitrary shape.
        dtype: NumPy dtype for the returned copy/view.

    Returns:
        Dense NumPy array with ``dtype``.
    """
    if 'scipy.sparse' in str(type(array)):
        array = array.todense()
    return np.array(array, dtype=dtype)

def transform_mat(R: Tensor, t: Tensor) -> Tensor:
    """Pack batched rotations and translations into homogeneous transforms.

    Args:
        R: Rotation matrices of shape ``[B, 3, 3]``.
        t: Translation columns of shape ``[B, 3, 1]`` in model-coordinate
            units, on the same dtype and device as ``R``.

    Returns:
        Homogeneous transformation matrices of shape ``[B, 4, 4]``.
    """

    return torch.cat([F.pad(R, [0, 0, 0, 1]),
                      F.pad(t, [0, 0, 0, 1], value=1)], dim=2)

def batch_rodrigues(
    rot_vecs: Tensor,
    epsilon: float = 1e-8,
) :
    """Convert batched axis-angle vectors to rotation matrices.

    Args:
        rot_vecs: Floating-point axis-angle rotations of shape ``[B, 3]`` in
            radians, on any device.
        epsilon: Historical numerical-stability parameter retained in the API.
            The implementation uses a fixed ``1e-8`` offset.

    Returns:
        Rotation matrices of shape ``[B, 3, 3]`` with the input dtype/device.
    """
    batch_size = rot_vecs.shape[0]
    device, dtype = rot_vecs.device, rot_vecs.dtype

    angle = torch.norm(rot_vecs + 1e-8, dim=1, keepdim=True)
    rot_dir = rot_vecs / angle

    cos = torch.unsqueeze(torch.cos(angle), dim=1)
    sin = torch.unsqueeze(torch.sin(angle), dim=1)

    # Split the normalized rotation axis into one-column components.
    rx, ry, rz = torch.split(rot_dir, 1, dim=1)
    K = torch.zeros((batch_size, 3, 3), dtype=dtype, device=device)

    zeros = torch.zeros((batch_size, 1), dtype=dtype, device=device)
    K = torch.cat([zeros, -rz, ry, rz, zeros, -rx, -ry, rx, zeros], dim=1) \
        .view((batch_size, 3, 3))

    ident = torch.eye(3, dtype=dtype, device=device).unsqueeze(dim=0)
    rot_mat = ident + sin * K + (1 - cos) * torch.bmm(K, K)
    return rot_mat
def batch_rigid_transform(
    rot_mats: Tensor,
    joints: Tensor,
    parents: Tensor,
    dtype=torch.float32
) -> Tensor:
    """Propagate local joint transforms through a kinematic tree.

    Args:
        rot_mats: Local rotation matrices of shape ``[B, J, 3, 3]``.
        joints: Rest-pose joint locations of shape ``[B, J, 3]`` in model
            coordinate units.
        parents: Integer parent indices of shape ``[J]`` in topological order;
            the root entry is conventionally ``-1``.
        dtype: Compatibility argument used when constructing transforms.

    Returns:
        Posed joint locations of shape ``[B, J, 3]`` in the same coordinate
        units as ``joints``.
    """

    joints = torch.unsqueeze(joints, dim=-1)

    rel_joints = joints.clone()
    rel_joints[:, 1:] -= joints[:, parents[1:]]

    transforms_mat = transform_mat(
        rot_mats.reshape(-1, 3, 3),
        rel_joints.reshape(-1, 3, 1)).reshape(-1, joints.shape[1], 4, 4)

    transform_chain = [transforms_mat[:, 0]]
    for i in range(1, parents.shape[0]):
        # Parent-relative rest offsets make the matrix product follow the tree.
        curr_res = torch.matmul(transform_chain[parents[i]],
                                transforms_mat[:, i])
        transform_chain.append(curr_res)

    transforms = torch.stack(transform_chain, dim=1)

    # Homogeneous transforms store posed joint positions in their last column.
    posed_joints = transforms[:, :, :3, 3]
    return posed_joints
def lbsJ(
    betas: Tensor,
    pose: Tensor,
    v_template: Tensor,
    shapedirs: Tensor,
    J_regressor: Tensor,
    parents: Tensor,
) :
    """Compute SMPL-family joints with shape blending and forward kinematics.

    This is the joint-only linear-blend-skinning path used by motion decoding;
    it omits mesh skinning because judge and export consumers need joints only.

    Args:
        betas: Shape and expression coefficients of shape ``[B, L]``.
        pose: Concatenated axis-angle joint rotations of shape ``[B, J * 3]``
            in radians.
        v_template: Template vertices of shape ``[V, 3]`` in model units.
        shapedirs: Blend-shape directions of shape ``[V, 3, L]``.
        J_regressor: Joint regressor of shape ``[J, V]``.
        parents: Integer kinematic-tree parent indices of shape ``[J]``.

    Returns:
        Posed joint locations of shape ``[B, J, 3]`` in model coordinates,
        preserving the coefficient tensor's dtype and device.
    """
    batch_size = max(betas.shape[0], pose.shape[0])
    device, dtype = betas.device, betas.dtype
    # Add shape contribution
    blend_shape = torch.einsum('bl,mkl->bmk', [betas, shapedirs.to(device)])
    v_shaped = v_template.to(device) + blend_shape
    J = torch.einsum('bik,ji->bjk', [v_shaped, J_regressor.to(device)])
    rot_mats = batch_rodrigues(pose.view(-1, 3)).view(
        [batch_size, -1, 3, 3])
    J_transformed = batch_rigid_transform(rot_mats, J, parents.to(device), dtype=dtype)

    return J_transformed
class SMPLJoint():
    """Load an SMPL-X asset and expose joint-only forward kinematics.

    The class is a lightweight inference helper rather than ``nn.Module``;
    model arrays are moved to the pose device inside :func:`lbsJ`.
    """
    NUM_BODY_JOINTS = 21
    NUM_HAND_JOINTS = 15
    NUM_FACE_JOINTS = 3
    NUM_JOINTS = NUM_BODY_JOINTS + 2 * NUM_HAND_JOINTS + NUM_FACE_JOINTS
    EXPRESSION_SPACE_DIM = 100
    NECK_IDX = 12

    def __init__(
        self, model_path: str,
        num_expression_coeffs: int = 10,
        gender: str = 'neutral',
        dtype=torch.float32,
        ext: str = 'npz',
    ) -> None:
        """Load the neutral/body model arrays required for joint regression.

        Args:
            model_path: SMPL-X ``.npz``/``.pkl`` file or directory containing
                ``SMPLX_<GENDER>.<ext>``.
            num_expression_coeffs: Number of expression directions to retain;
                capped by the model asset's available space.
            gender: Model filename gender when ``model_path`` is a directory.
            dtype: Floating-point dtype for cached model tensors.
            ext: Serialized model format, either ``"npz"`` or ``"pkl"``.

        Raises:
            AssertionError: If the resolved model asset does not exist.
            ValueError: If ``ext`` is unsupported.
        """
        self.SHAPE_SPACE_DIM = 300
        # Directory inputs follow the SMPL-X distribution's filename scheme.
        if osp.isdir(model_path):
            model_fn = 'SMPLX_{}.{ext}'.format(gender.upper(), ext=ext)
            smplx_path = os.path.join(model_path, model_fn)
        else:
            smplx_path = model_path
        assert osp.exists(smplx_path), 'Path {} does not exist!'.format(
            smplx_path)

        if ext == 'pkl':
            with open(smplx_path, 'rb') as smplx_file:
                model_data = pickle.load(smplx_file, encoding='latin1')
        elif ext == 'npz':
            model_data = np.load(smplx_path, allow_pickle=True)
        else:
            raise ValueError('Unknown extension: {}'.format(ext))

        data_struct = Struct(**model_data)

        shapedirs = data_struct.shapedirs
        self.shapedirs = to_tensor(to_np(shapedirs[:,:,:10]), dtype=dtype)
        self.v_template = to_tensor(to_np(data_struct.v_template), dtype=dtype)
        self.J_regressor = to_tensor(to_np(data_struct.J_regressor), dtype=dtype)
        parents = to_tensor(to_np(data_struct.kintree_table[0]), dtype=torch.long)
        parents[0] = -1
        self.parents = parents
        if len(shapedirs.shape) < 3:
            shapedirs = shapedirs[:, :, None]
        if (shapedirs.shape[-1] < self.SHAPE_SPACE_DIM +
                self.EXPRESSION_SPACE_DIM):
            print(f'WARNING: You are using a {self.name()} model, with only'
                  ' 10 shape and 10 expression coefficients.')
            expr_start_idx = 10
            expr_end_idx = 20
            num_expression_coeffs = min(num_expression_coeffs, 10)
        else:
            expr_start_idx = self.SHAPE_SPACE_DIM
            expr_end_idx = self.SHAPE_SPACE_DIM + num_expression_coeffs
            num_expression_coeffs = min(
                num_expression_coeffs, self.EXPRESSION_SPACE_DIM)

        self._num_expression_coeffs = num_expression_coeffs

        expr_dirs = shapedirs[:, :, expr_start_idx:expr_end_idx]
        self.expr_dirs = to_tensor(to_np(expr_dirs), dtype=dtype)


    def forward(
        self,
        betas: Optional[Tensor] = None,
        global_orient: Optional[Tensor] = None,
        body_pose: Optional[Tensor] = None,
        left_hand_pose: Optional[Tensor] = None,
        right_hand_pose: Optional[Tensor] = None,
        transl: Optional[Tensor] = None,
        expression: Optional[Tensor] = None,
        jaw_pose: Optional[Tensor] = None,
        leye_pose: Optional[Tensor] = None,
        reye_pose: Optional[Tensor] = None,
    ) :
        """Regress posed SMPL-X joints from axis-angle pose parameters.

        Args:
            betas: Optional shape coefficients ``[B, 10]``. Defaults to zeros.
            global_orient: Required root axis-angle rotation ``[B, 3]`` in
                radians.
            body_pose: Required body axis-angle rotations ``[B, 21 * 3]`` in
                radians; its dtype/device determine generated defaults.
            left_hand_pose: Optional left-hand pose ``[B, 15 * 3]`` in radians.
            right_hand_pose: Optional right-hand pose ``[B, 15 * 3]`` in radians.
            transl: Required root translation ``[B, 3]`` in model-coordinate
                units (normally metres for the supplied SMPL-X asset).
            expression: Optional expression coefficients ``[B, 10]``.
            jaw_pose: Optional jaw axis-angle rotation ``[B, 3]`` in radians.
            leye_pose: Optional left-eye axis-angle rotation ``[B, 3]``.
            reye_pose: Optional right-eye axis-angle rotation ``[B, 3]``.

        Returns:
            Floating-point joint positions of shape ``[B, J, 3]`` on the
            ``body_pose`` device, translated into the caller's coordinate frame.

        Notes:
            Despite their optional annotations, ``body_pose``,
            ``global_orient``, and ``transl`` are required by the current
            implementation.
        """

        # Optional face, hand, and shape terms default to the neutral model.
        dtype, device = body_pose.dtype, body_pose.device
        batch_size = body_pose.shape[0]
        betas = betas if betas is not None else torch.zeros([batch_size, 10],
                                dtype=dtype, device=device)

        left_hand_pose = (left_hand_pose if left_hand_pose is not None else
                          torch.zeros([batch_size, 45], dtype=dtype, device=device))
        right_hand_pose = (right_hand_pose if right_hand_pose is not None else
                           torch.zeros([batch_size, 45], dtype=dtype, device=device))
        jaw_pose = jaw_pose if jaw_pose is not None else torch.zeros([batch_size, 3], dtype=dtype, device=device)
        leye_pose = leye_pose if leye_pose is not None else torch.zeros([batch_size, 3], dtype=dtype, device=device)
        reye_pose = reye_pose if reye_pose is not None else torch.zeros([batch_size, 3], dtype=dtype, device=device)
        expression = expression if expression is not None else torch.zeros(
                    [batch_size, 10], dtype=dtype, device=device)

        full_pose = torch.cat([global_orient.reshape(-1, 1, 3),
                               body_pose.reshape(-1, self.NUM_BODY_JOINTS, 3),
                               jaw_pose.reshape(-1, 1, 3),
                               leye_pose.reshape(-1, 1, 3),
                               reye_pose.reshape(-1, 1, 3),
                               left_hand_pose.reshape(-1, 15, 3),
                               right_hand_pose.reshape(-1, 15, 3)
                               ],
                              dim=1).reshape(-1, 165)

        batch_size = max(betas.shape[0], global_orient.shape[0],
                         body_pose.shape[0])
        # Shape and expression share the model asset's blend-shape basis.
        scale = int(batch_size / betas.shape[0])
        if scale > 1:
            betas = betas.expand(scale, -1)
        shape_components = torch.cat([betas, expression], dim=-1)

        shapedirs = torch.cat([self.shapedirs, self.expr_dirs], dim=-1)

        joints = lbsJ(shape_components, full_pose, self.v_template,
                      shapedirs,self.J_regressor, self.parents
                        )

        joints += transl.unsqueeze(dim=1)
        return joints
