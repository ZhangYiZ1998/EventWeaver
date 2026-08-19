"""Geometric and interaction losses for motion-denoising training.

The losses in this module operate on batched PyTorch tensors and preserve the
training code's existing reduction order. Boolean masks use ``True`` for valid
elements; callers must not interpret them as padding masks.
"""

import torch
import torch.nn as nn
from common.datautil import *
#from pytorch3d import transforms as tr
from common.rotation_conversions import *
kinematic_chain = [[0, 2, 5, 8, 11],
                 [0, 1, 4, 7, 10],
                 [0, 3, 6, 9, 12, 15],
                 [9, 14, 17, 19, 21],
                 [9, 13, 16, 18, 20]]

def d6between(p1, p2):
    """Compute the relative rotation from two 6D rotation representations.

    Args:
        p1: Tensor with trailing dimension 6 on any floating-point device.
        p2: Tensor broadcast-compatible with ``p1`` and trailing dimension 6.

    Returns:
        Rotation-matrix tensor with shape ``broadcast(p1, p2)[:-1] + (3, 3)``.
    """
    p1_rot = rotation_6d_to_matrix(p1)
    p2_rot = rotation_6d_to_matrix(p2)
    return p2_rot @ p1_rot.transpose(-1, -2)

def vector_loss(coords, gt, mask=None):
    """Compare predicted and target frame-to-frame displacement vectors.

    For valid adjacent pairs, let ``v`` and ``v_hat`` be the target and
    predicted displacements. The returned terms are ``mean(abs(|v|-|v_hat|)) /
    (mean(|v|)+1e-6)``, ``MSE(v_hat, v) / (mean(v)+1e-6)``, and the mean
    Euclidean distance between nonzero unit vectors. The second denominator is
    the signed elementwise mean of ``v``; this intentionally preserves the
    training objective rather than replacing it with a magnitude statistic.

    Args:
        coords: Floating-point predicted coordinates of shape ``[B, T, D]``.
        gt: Target coordinates with the same shape, dtype, and device as
            ``coords``.
        mask: Optional boolean tensor of shape ``[B, T]``. ``True`` marks a
            valid frame, and a displacement is included only when both of its
            endpoint frames are valid. ``None`` includes every frame.

    Returns:
        A tuple ``(amplitude_error, velocity_error, direction_error)`` of
        scalar tensors. Direction vectors with norm at most ``1e-6`` are
        excluded from the direction-error denominator.

    Notes:
        At least one adjacent pair should be valid. With no valid pair, the
        underlying mean reductions can produce ``NaN``.
    """
    if mask is None:
        mask = torch.ones_like(coords[..., 0], dtype=torch.bool)

    # A displacement is valid only when both endpoint frames are valid.
    mask_next = mask[:, 1:] & mask[:, :-1]  # [B, T-1]
    gt1 = gt[:, :-1, :][mask_next]      # [N, 2]
    gt2 = gt[:, 1:, :][mask_next]       # [N, 2]
    pred1 = coords[:, :-1, :][mask_next]
    pred2 = coords[:, 1:, :][mask_next]

    vgt = gt2 - gt1        # [N, 2]
    vpre = pred2 - pred1   # [N, 2]
    vel_err = nn.MSELoss()(vpre, vgt) / (vgt.mean() + 1e-6)  # Signed-mean normalization is part of the objective.

    n1 = torch.norm(vgt, dim=-1)    # [N]
    n2 = torch.norm(vpre, dim=-1)   # [N]

    # Normalize magnitude error by the mean target speed.
    amp_err = torch.abs(n1 - n2).mean() / (n1.mean() + 1e-6)

    # Euclidean distance between unit vectors measures directional mismatch.
    eps = 1e-6
    valid = (n1 > eps) & (n2 > eps)
    u1 = torch.zeros_like(vgt)
    u2 = torch.zeros_like(vpre)
    if valid.any():
        u1 = torch.where(valid.unsqueeze(-1), vgt / (n1.unsqueeze(-1) + eps), u1)
        u2 = torch.where(valid.unsqueeze(-1), vpre / (n2.unsqueeze(-1) + eps), u2)
    dir_err = torch.norm(u1 - u2, dim=-1)
    dir_err = torch.where(valid, dir_err, torch.zeros_like(dir_err))
    dir_err = dir_err.sum() / (valid.sum() + eps)



    return amp_err, vel_err, dir_err

def error_path(true_seq, pred, mask=None):
    """Penalize distance to and temporal displacement along a target path.

    Each selected prediction frame is matched to its nearest point anywhere in
    the corresponding target sequence. Its penalty is the Euclidean matching
    distance plus the target-path arc length between the prediction's frame
    index and that nearest target index. The result is averaged over selected
    prediction frames.

    Args:
        true_seq: Floating-point target tensor of shape ``[B, T, D]``.
        pred: Predicted tensor of shape ``[B, T, D]`` on the same device.
        mask: Optional boolean tensor of shape ``[B, T]``. ``True`` selects a
            prediction frame for the average; ``None`` selects every frame.

    Returns:
        Scalar tensor on ``true_seq.device``. Returns exact zero when no frame
        is selected.
    """
    B, T, D = true_seq.shape
    loss_sum = 0.0
    count = 0
    for i in range(B):
        idxs = torch.arange(T, device=true_seq.device) if mask is None else torch.where(mask[i])[0]
        for t in idxs:
            dists = torch.norm(true_seq[i] - pred[i, t], dim=1)  # (T,)
            t_nearest = torch.argmin(dists).item()
            loss1 = dists[t_nearest]
            if t_nearest < t:
                path = true_seq[i, t_nearest:t+1]
                loss2 = torch.sum(torch.norm(path[1:] - path[:-1], dim=1))
            elif t_nearest > t:
                path = true_seq[i, t:t_nearest+1]
                loss2 = torch.sum(torch.norm(path[1:] - path[:-1], dim=1))
            else:
                loss2 = torch.tensor(0.0, device=true_seq.device)
            loss_sum += (loss1 + loss2)
            count += 1
    if count == 0:
        return torch.tensor(0.0, device=true_seq.device)
    return loss_sum / count

class InterLoss(nn.Module):
    """Accumulate weighted interaction losses for paired-person motion.

    The objective stores four weighted terms in ``losses``: the caller-supplied
    simple loss (weight 5), relative rotation (0.1), predicted-distance-map
    matching below 1 distance unit (3), and target joint affinity below 0.1
    distance unit (3). These thresholds and weights are fixed training-objective
    settings. Calling ``forward`` mutates cached tensor views and ``losses``;
    retrieve the resulting dictionary with ``accum_loss``.

    Args:
        recons_loss: Elementwise reduction, one of ``"l1"``, ``"l2"``, or
            ``"l1_smooth"``.
        nb_joints: Number of joints per person in the packed feature tensor.
    """
    def __init__(self, recons_loss, nb_joints):
        super(InterLoss, self).__init__()
        self.nb_joints = nb_joints
        if recons_loss == 'l1':
            self.Loss = torch.nn.L1Loss(reduction='none')
        elif recons_loss == 'l2':
            self.Loss = torch.nn.MSELoss(reduction='none')
        elif recons_loss == 'l1_smooth':
            self.Loss = torch.nn.SmoothL1Loss(reduction='none')

        self.weights = {}
        self.weights["RO"] = 0.1
        self.weights["JA"] = 3
        self.weights["DM"] = 3
        self.weights["simple"] = 5
        self.losses = {}

    def seq_masked_mse(self, prediction, target, mask):
        loss = self.Loss(prediction, target).mean(dim=-1, keepdim=True)
        loss = (loss * mask).sum() / (mask.sum() + 1.e-7)
        return loss

    def mix_masked_mse(self, prediction, target, mask, batch_mask, contact_mask=None, dm_mask=None):
        """Reduce an elementwise reconstruction loss through nested masks.

        ``dm_mask`` first normalizes over the feature axis, ``contact_mask``
        optionally normalizes over contacts, ``mask`` normalizes over the last
        three remaining axes per batch item, and ``batch_mask`` then averages
        valid batch items. All masks use nonzero/``True`` for included values;
        every denominator has an ``1e-7`` guard.

        Returns:
            A scalar tensor using the configured L1, L2, or smooth-L1 loss.
        """
        if dm_mask is not None:
            loss = (self.Loss(prediction, target) * dm_mask).sum(dim=-1, keepdim=True)/ (dm_mask.sum(dim=-1, keepdim=True) + 1.e-7)
        else:
            loss = self.Loss(prediction, target).mean(dim=-1, keepdim=True)  # [b,t,p,4,1]
        if contact_mask is not None:
            loss = (loss[..., 0] * contact_mask).sum(dim=-1, keepdim=True) / (contact_mask.sum(dim=-1, keepdim=True) + 1.e-7)
        # print("loss shape: ", loss.shape)

        loss = (loss * mask).sum(dim=(-1, -2, -3)) / (mask.sum(dim=(-1, -2, -3)) + 1.e-7)  # [b]
        loss = (loss * batch_mask).sum(dim=0) / (batch_mask.sum(dim=0) + 1.e-7)

        return loss

    def forward(self, prediction, target, mask, timestep_mask,simpleloss):
        """Populate the weighted paired-person loss terms.

        Args:
            prediction: Packed floating-point tensor whose prefix contains
                global joint positions, joint velocities, and one 6D root
                rotation per person.
            target: Ground-truth tensor with the same shape and device.
            mask: Inclusion mask broadcastable over paired-person loss maps;
                ``True`` means valid.
            timestep_mask: Batch-level inclusion weights used after per-sample
                reduction; nonzero means valid.
            simpleloss: Scalar base reconstruction loss supplied by the caller.

        Returns:
            ``None``. The method updates ``self.losses`` and cached tensor views.
        """
        B, T = prediction.shape[:2]
        self.losses["simple"] = simpleloss * self.weights["simple"]
        # target = self.normalizer.backward(motion_gt, global_rt=True)
        # prediction = self.normalizer.backward(motion_pred, global_rt=True)
        
        self.pred_g_joints = prediction[..., :self.nb_joints * 3].reshape(B, T, -1, self.nb_joints, 3)
        self.tgt_g_joints = target[..., :self.nb_joints * 3].reshape(B, T, -1, self.nb_joints, 3)
        self.pre_vel = prediction[..., self.nb_joints * 3:self.nb_joints * 6].reshape(B, T,-1, self.nb_joints, 3)
        self.tgt_vel = target[..., self.nb_joints * 3:self.nb_joints * 6].reshape(B, T,-1, self.nb_joints, 3)
        self.pred_rot = prediction[..., self.nb_joints * 6:self.nb_joints * 6 +6]
        self.tgt_rot = target[..., self.nb_joints * 6:self.nb_joints * 6 + 6]
        self.mask = mask
        self.timestep_mask = timestep_mask

        self.forward_distance_map(thresh=1)
        self.forward_joint_affinity(thresh=0.1)
        self.forward_relatvie_rot()
        self.accum_loss()


    def forward_relatvie_rot(self):
        """Store the masked relative-root-rotation loss for two people."""
        pred_relative_rot = d6between(self.pred_rot[..., 0, :], self.pred_rot[..., 1, :]).reshape(self.mask.shape[:2] + (9,))
        tgt_relative_rot = d6between(self.tgt_rot[..., 0, :], self.tgt_rot[..., 1, :]).reshape(self.mask.shape[:2] + (9,))
        # print("pred_relative_rot shape: ", pred_relative_rot.shape)
        # print("mask shape: ", self.mask[..., 0, :].shape)
        self.losses["RO"] = self.mix_masked_mse(pred_relative_rot,
                                                tgt_relative_rot,
                                                self.mask[..., 0, :], self.timestep_mask) * self.weights["RO"]


    def forward_distance_map(self, thresh):
        """Match cross-person joint distances selected by predicted proximity.

        Args:
            thresh: Distance-unit cutoff. Entries with predicted distance below
                this value are included; ``forward`` uses the fixed value 1.
        """
        pred_g_joints = self.pred_g_joints.reshape(self.mask.shape[:-1] + (-1,))
        tgt_g_joints = self.tgt_g_joints.reshape(self.mask.shape[:-1] + (-1,))

        pred_g_joints1 = pred_g_joints[..., 0:1, :].reshape(-1, self.nb_joints, 3)
        pred_g_joints2 = pred_g_joints[..., 1:2, :].reshape(-1, self.nb_joints, 3)
        tgt_g_joints1 = tgt_g_joints[..., 0:1, :].reshape(-1, self.nb_joints, 3)
        tgt_g_joints2 = tgt_g_joints[..., 1:2, :].reshape(-1, self.nb_joints, 3)

        pred_distance_matrix = torch.cdist(pred_g_joints1.contiguous(), pred_g_joints2).reshape(
            self.mask.shape[:-2] + (1, -1,))
        tgt_distance_matrix = torch.cdist(tgt_g_joints1.contiguous(), tgt_g_joints2).reshape(
            self.mask.shape[:-2] + (1, -1,))

        distance_matrix_mask = (pred_distance_matrix < thresh).float()
        self.losses["DM"] = self.mix_masked_mse(pred_distance_matrix, tgt_distance_matrix,
                                                                self.mask[..., 0:1, :],
                                                                self.timestep_mask, dm_mask=distance_matrix_mask) * self.weights["DM"]

    def forward_joint_affinity(self, thresh):
        """Penalize predicted separation for target-affine joint pairs.

        Args:
            thresh: Distance-unit cutoff on the target distance map. ``forward``
                uses 0.1 as the fixed affinity radius.
        """
        pred_g_joints = self.pred_g_joints.reshape(self.mask.shape[:-1] + (-1,))
        tgt_g_joints = self.tgt_g_joints.reshape(self.mask.shape[:-1] + (-1,))

        pred_g_joints1 = pred_g_joints[..., 0:1, :].reshape(-1, self.nb_joints, 3)
        pred_g_joints2 = pred_g_joints[..., 1:2, :].reshape(-1, self.nb_joints, 3)
        tgt_g_joints1 = tgt_g_joints[..., 0:1, :].reshape(-1, self.nb_joints, 3)
        tgt_g_joints2 = tgt_g_joints[..., 1:2, :].reshape(-1, self.nb_joints, 3)

        pred_distance_matrix = torch.cdist(pred_g_joints1.contiguous(), pred_g_joints2).reshape(
            self.mask.shape[:-2] + (1, -1,))
        tgt_distance_matrix = torch.cdist(tgt_g_joints1.contiguous(), tgt_g_joints2).reshape(
            self.mask.shape[:-2] + (1, -1,))

        distance_matrix_mask = (tgt_distance_matrix < thresh).float()

        self.losses["JA"] = self.mix_masked_mse(pred_distance_matrix, torch.zeros_like(tgt_distance_matrix),
                                                                self.mask[..., 0:1, :],
                                                                self.timestep_mask, dm_mask=distance_matrix_mask) * self.weights["JA"]

    def accum_loss(self):
        loss = 0
        for term in self.losses.keys():
            loss += self.losses[term]
        self.losses["total"] = loss
        return self.losses



class GeometricLoss(nn.Module):
    """Compute weighted single-motion geometric training terms.

    Inputs to ``forward`` contain joint position, velocity, and 6D rotation in
    the trailing 12 channels. The active objective returns velocity, foot
    contact, global-joint, and root-relative local-joint losses, each with
    weight 1. Joint-position terms use a linearly increasing time weight from
    1 through ``T`` and intentionally do not consume the supplied masks.
    """
    def __init__(self, recons_loss, nb_joints, name,normer):
        super(GeometricLoss, self).__init__()
        self.name = name
        self.nb_joints = nb_joints
        self.normer = normer
        if recons_loss == 'l1':
            self.Loss = torch.nn.L1Loss(reduction='none')
        elif recons_loss == 'l2':
            self.Loss = torch.nn.MSELoss(reduction='none')
        elif recons_loss == 'l1_smooth':
            self.Loss = torch.nn.SmoothL1Loss(reduction='none')


        self.fids = [7, 10, 8, 11]

        self.weights = {}
        self.weights["VEL"] = 1.0
        self.weights["BL"] = 10.0
        self.weights["FC"] = 1.0
        self.weights["POSE"] = 1.0
        self.weights["TR"] = 1.0
        self.weights["Joint"] = 1.0
        self.weights["Joint_local"] = 1.0
        self.losses = {}

    def seq_masked_mse(self, prediction, target, mask):
        loss = self.Loss(prediction, target).mean(dim=-1, keepdim=True)
        loss = (loss * mask).sum() / (mask.sum() + 1.e-7)
        return loss

    def mix_masked_mse(self, prediction, target, mask, batch_mask, contact_mask=None, dm_mask=None):
        """Reduce elementwise reconstruction error using inclusion masks.

        Nonzero/``True`` entries are included. Optional feature and contact
        masks are normalized first, followed by sequence mask and batch mask;
        denominators use an ``1e-7`` guard. If ``mask`` is ``None``, the loss is
        averaged globally.
        """
        if dm_mask is not None:
            loss = (self.Loss(prediction, target) * dm_mask).sum(dim=-1, keepdim=True)/ (dm_mask.sum(dim=-1, keepdim=True) + 1.e-7)  # [b,t,p,4,1]
        else:
            loss = self.Loss(prediction, target).mean(dim=-1, keepdim=True)  
        if contact_mask is not None:
            loss = (loss[..., 0] * contact_mask).sum(dim=-1, keepdim=True) / (contact_mask.sum(dim=-1, keepdim=True) + 1.e-7)
        if mask is not None:
            loss = (loss * mask).sum(dim=(-1, -2)) / (mask.sum(dim=(-1, -2)) + 1.e-7)  # [b]
            loss = (loss * batch_mask).sum(dim=0) / (batch_mask.sum(dim=0) + 1.e-7)
        else:
            loss = loss.mean()
        return loss

    def forward(self, prediction, target, mask=None, timestep_mask=None):
        """Compute the active geometric losses without summing them.

        Args:
            prediction: Floating-point tensor of shape ``[B, T, J, 12]`` with
                position ``0:3``, velocity ``3:6``, and rotation 6D ``6:12``.
            target: Ground-truth tensor with the same shape, dtype, and device.
            mask: Optional inclusion mask broadcastable to per-joint losses;
                ``True`` means valid.
            timestep_mask: Batch inclusion weights used by masked reductions.

        Returns:
            Mutable dictionary of scalar tensors. Active keys are ``VEL``,
            ``FC``, ``Joint``, and ``LocalJ``; calling the method updates cached
            tensors and this dictionary in place.
        """
        B, T ,J,D= prediction.shape
        self.pred_g_joints = prediction[..., :3]
        self.tgt_g_joints = target[..., :3] # (B,T,J,3)
        self.pre_vel = prediction[..., 3:6]
        self.tgt_vel = target[...,  3: 6] # (B,T,J,3)
        self.pred_rot = prediction[...,:1, 6:]
        self.tgt_rot = target[...,:1, 6:] # (B,T,1,6)
        self.pred_pose = prediction[..., 6:]
        self.tgt_pose = target[..., 6:] # (B,T,J,6)
        self.pred_trans = prediction[...,:1, :3]
        self.tgt_trans = target[...,:1, :3] #(B,T,1,3)
        self.mask = mask
        self.timestep_mask = timestep_mask

        self.forward_vel()
        # self.forward_bone_length()
        self.forward_contact()
        # self.forward_6d_pose()
        self.forward_joint_position()
        self.forward_local_joint_position()
        #self.accum_loss()
        return self.losses



    def forward_6d_pose(self):
        self.losses["POSE_6d"] = self.mix_masked_mse(self.pred_pose, self.tgt_pose, self.mask, self.timestep_mask) * self.weights["POSE"]

    def forward_joint_position(self):
        pre = self.normer.forward(self.pred_g_joints, 'joint')
        gt = self.normer.forward(self.tgt_g_joints, 'joint')
        self.losses["Joint"] = self.time_weight_loss(pre, gt) * self.weights["Joint"]

    def forward_vel(self):
        pre = self.normer.forward(self.pre_vel, 'jointvel')
        gt = self.normer.forward(self.tgt_vel, 'jointvel')
        self.losses["VEL"] = self.mix_masked_mse(pre, gt, self.mask, self.timestep_mask) * self.weights["VEL"]


    def forward_local_joint_position(self):
        R_current = rotation_6d_to_matrix(self.pred_rot[..., 0, :])
        R_target = rotation_6d_to_matrix(self.tgt_rot[..., 0, :])
        R_rel = torch.matmul(R_target.transpose(-1, -2), R_current)
        pre_local = torch.einsum('btij,btkj->btki', R_rel, self.pred_g_joints)
        pre_rel = pre_local - pre_local[..., 0:1, :]
        gt_rel = self.tgt_g_joints - self.tgt_g_joints[..., 0:1, :]
        pre_rel = self.normer.forward(pre_rel, 'joint')
        gt_rel = self.normer.forward(gt_rel, 'joint')
        self.losses["LocalJ"] = self.time_weight_loss(gt_rel, pre_rel) * self.weights["Joint_local"]

    def time_weight_loss(self,gt,pred):
        """Return MSE weighted by the one-based frame index before averaging."""
        B,T = pred.shape[:2]
        gt = gt.reshape(B, T, -1)
        pred = pred.reshape(B, T, -1)
        weights = torch.linspace(1.0, T, T).to(pred.device)  
        acumloss = ((pred - gt) ** 2 * weights[None,:,None]).mean()
        return acumloss
    def forward_contact(self):
        """Store foot-skating loss on frames detected as ground contact.

        Contact requires squared foot speed below 0.001 and height below the
        joint-specific thresholds ``[0.12, 0.05, 0.12, 0.05]`` for joints
        ``[7, 10, 8, 11]``. These are fixed motion-training protocol values.
        """

        feet_vel = self.pred_g_joints[:, 1:, self.fids, :] - self.pred_g_joints[:, :-1, self.fids,:]
        feet_h = self.pred_g_joints[:, :-1, self.fids, 1]


        contact = self.foot_detect(feet_vel, feet_h, 0.001)
        if self.mask is not None:
            mask = self.mask[:, :-1]
        else:
            mask =None
        self.losses["FC"] = self.mix_masked_mse(feet_vel, torch.zeros_like(feet_vel), mask,
                                                          self.timestep_mask,
                                                          contact) * self.weights["FC"]



    def forward_bone_length(self):
        pred_g_joints = self.pred_g_joints
        tgt_g_joints = self.tgt_g_joints
        pred_bones = []
        tgt_bones = []
        for chain in kinematic_chain:
            for i, joint in enumerate(chain[:-1]):
                pred_bone = (pred_g_joints[..., chain[i], :] - pred_g_joints[..., chain[i + 1], :]).norm(dim=-1,
                                                                                                         keepdim=True)  # [B,T,P,1]
                tgt_bone = (tgt_g_joints[..., chain[i], :] - tgt_g_joints[..., chain[i + 1], :]).norm(dim=-1,
                                                                                                      keepdim=True)
                pred_bones.append(pred_bone)
                tgt_bones.append(tgt_bone)

        pred_bones = torch.cat(pred_bones, dim=-1)
        tgt_bones = torch.cat(tgt_bones, dim=-1)

        self.losses["BL_"+self.name] = self.mix_masked_mse(pred_bones, tgt_bones, self.mask, self.timestep_mask) * self.weights[
            "BL"]


    def forward_traj(self):
        B, T = self.pred_g_joints.shape[:2]

        pred_traj = self.pred_g_joints[..., 0, [0, 2]]
        tgt_g_traj = self.tgt_g_joints[..., 0, [0, 2]]

        self.losses["TR_"+self.name] = self.mix_masked_mse(pred_traj, tgt_g_traj, self.mask, self.timestep_mask) * self.weights["TR"]


    def accum_loss(self):
        loss = 0
        for term in self.losses.keys():
            loss += self.losses[term]
        self.losses[self.name] = loss

    def foot_detect(self, feet_vel, feet_h, thres):
        """Return a float contact mask from squared speed and foot height.

        Args:
            feet_vel: Per-frame velocity tensor with trailing XYZ axis.
            feet_h: Foot heights aligned with ``feet_vel``.
            thres: Squared-speed threshold replicated across the four feet.

        Returns:
            Float tensor with 1 for contacts and 0 otherwise, on the velocity
            tensor's device.
        """
        velfactor, heightfactor = torch.Tensor([thres, thres, thres, thres]).to(feet_vel.device), torch.Tensor(
            [0.12, 0.05, 0.12, 0.05]).to(feet_vel.device)

        feet_x = (feet_vel[..., 0]) ** 2
        feet_y = (feet_vel[..., 1]) ** 2
        feet_z = (feet_vel[..., 2]) ** 2

        contact = (((feet_x + feet_y + feet_z) < velfactor) & (feet_h < heightfactor)).float()
        return contact
