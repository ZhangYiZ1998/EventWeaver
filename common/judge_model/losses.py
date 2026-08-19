import torch
import torch.nn as nn
from typing import Optional, Dict, Tuple, List
import torch.nn.functional as F
from common.datautil import get_local_joints,LocalNormalizer,Normalizer
joint_group = [ [3, 6, 9, 12, 15],[14, 17, 19, 21],[13, 16, 18, 20],[2, 5, 8, 11],[1, 4, 7, 10],[0],]
class GeometricLoss(nn.Module):
    """Combine normalized pose, motion, and root-trajectory reconstruction losses.

    This objective trains the part generator used by the paper's motion model.
    The fixed component weights preserve the released training protocol:
    position/trajectory/contact terms use weight 1, local/root velocity 0.5,
    rotation 0.5, and rotation velocity 0.2.
    """
    def __init__(self, recons_loss, nb_joints):
        super(GeometricLoss, self).__init__()

        self.nb_joints = nb_joints
        if recons_loss == 'l1':
            self.Loss = torch.nn.L1Loss(reduction='none')
        elif recons_loss == 'l2':
            self.Loss = torch.nn.MSELoss(reduction='none')
        elif recons_loss == 'l1_smooth':
            self.Loss = torch.nn.SmoothL1Loss(reduction='none')
        self.local_normalizer = LocalNormalizer()
        self.normalizer = Normalizer()
        self.fids = [7, 10, 8, 11]

        self.weights = {
            "localposi": 1,
            "localvel": 0.5,
            "rot": 0.5,
            "rot_vel": 0.2,
            "FC": 1,
            "traj": 1,
            "traj_vel": 0.5
        }
        self.losses = {}
        self.batchloss = {}
    def mix_masked_mse(self, prediction, target, timepad_mask,joint_mask=None, contact_mask=None): 
        """Reduce an elementwise reconstruction loss over valid frames and joints.

        Args:
            prediction: Floating-point tensor of shape ``[B, T, J, C]``.
            target: Tensor matching ``prediction`` in shape, dtype, and device.
            timepad_mask: Boolean-compatible padding mask of shape ``[B, T]``;
                ``False`` marks frames included in the loss.
            joint_mask: Optional floating-point joint weights of shape ``[B, J]``.
            contact_mask: Optional contact-selection mask intended to match the
                reduced loss shape ``[B, T, J]``.

        Returns:
            Pair ``(loss, loss_batch)`` containing a scalar tensor and a
            per-sample tensor of shape ``[B]``.

        Notes:
            The contact-loss call is disabled in :meth:`forward`. The current
            contact branch hard-codes a leading size of four, and the dormant
            :meth:`forward_contact` call passes its contact tensor positionally
            as ``joint_mask``. It is therefore unsafe to enable or call with
            ``contact_mask`` until that implementation is corrected.
        """

        loss = self.Loss(prediction, target).mean(dim=-1) # [b,t,j]
        mask = timepad_mask == False# [b,t]
        mask = mask.unsqueeze(-1)# [b,t,1]
        if contact_mask is not None:
            mask = mask.expand(4, -1, -1)
            mask = mask & contact_mask.bool()

        if joint_mask is not None: # [B,J]
            loss = loss * joint_mask.unsqueeze(1)  # [B,T,J]
        loss_batch = (loss* mask).sum(dim=(-1,-2)) / (mask.sum(dim=(-1,-2)) + 1.e-7)  # [B]
        loss = (loss* mask).sum() / mask.sum()
        return loss, loss_batch

    def forward(self, motion_pred, motion_gt, timepad_mask ,group_mask):
        """Evaluate the released weighted geometric reconstruction objective.

        Args:
            motion_pred: Predicted floating-point motion ``[B, T, J, 18]``.
                Channels are global position ``0:3``, global velocity ``3:6``,
                rot6d ``6:12``, and rotational velocity ``12:18``.
            motion_gt: Ground truth matching ``motion_pred``.
            timepad_mask: Boolean-compatible padding mask ``[B, T]`` where
                ``True`` denotes padding.
            group_mask: Pair ``(part_mask, traj_mask)``. ``part_mask`` has shape
                ``[B, 6]`` in ``[spine, lhand, rhand, lleg, rleg, root]`` order;
                selected groups receive twice the joint weight. ``traj_mask``
                selects samples whose root-trajectory weight is doubled.

        Returns:
            Tuple ``(total, total_per_sample, components)`` containing a scalar
            loss, ``[B]`` per-sample losses, and the component-loss dictionary.

        Notes:
            Foot-contact loss exists as a dormant helper but is intentionally
            excluded from the current released objective.
        """
        self.pred = motion_pred
        self.tgt = motion_gt
        self.timepad_mask = timepad_mask
        B = timepad_mask.shape[0]
        device = timepad_mask.device

        part_mask,traj_mask = group_mask
        self.traj_mask = torch.ones(B, 1).to(device)
        self.traj_mask[traj_mask] *= 2
        joint_mask = torch.ones(B, self.nb_joints).to(device)
        for i, group in enumerate(joint_group):
            if (part_mask[:,i]).sum()==0:
                continue
            for j in range(B):
                if part_mask[j, i]:
                    joint_mask[j, group] = 2
        self.joint_mask = joint_mask/joint_mask.sum(dim=1,keepdim=True)

        self.forward_local_pose()
        self.forward_rot()
        self.forward_traj()
        #self.forward_contact()
        self.losses['ms_total'] = 0.0
        self.batchloss['ms_total'] = 0.0

        for key in self.weights.keys():
            if key not in self.losses:
                continue
            self.losses['ms_total'] += self.weights[key] * self.losses[key] 
            self.batchloss['ms_total'] += self.weights[key] * self.batchloss[key]
        return self.losses['ms_total'],self.batchloss['ms_total'],self.losses
        #return self.losses

    def forward_local_pose(self):
        root_rot_pred = self.pred[:, :, :1, 6:12]
        root_rot_tgt = self.tgt[:, :, :1, 6:12]
        pred_local_joints = get_local_joints(self.pred[...,:3],root_rot_pred )
        tgt_local_joints = get_local_joints(self.tgt[...,:3],root_rot_tgt )
        pred_local_vel = pred_local_joints[:,1:]- pred_local_joints[:,:-1]
        tgt_local_vel = tgt_local_joints[:,1:]- tgt_local_joints[:,:-1]

        pred_normed = self.local_normalizer.posi_forward(pred_local_joints)
        tgt_normed = self.local_normalizer.posi_forward(tgt_local_joints)
        
        pred_vel_normed = self.local_normalizer.vel_forward(pred_local_vel)
        tgt_vel_normed = self.local_normalizer.vel_forward(tgt_local_vel)

        self.losses['localposi'], self.batchloss['localposi'] = self.mix_masked_mse(pred_normed[...,1:,:], tgt_normed[...,1:,:], self.timepad_mask,self.joint_mask[:,1:])
        self.losses['localvel'], self.batchloss['localvel'] = self.mix_masked_mse(pred_vel_normed[...,1:,:], tgt_vel_normed[...,1:,:], self.timepad_mask[:,1:],self.joint_mask[:,1:])

    def forward_rot(self):
        pred_angle = self.normalizer.forward(self.pred[...,6:18],'angel')
        tgt_angle = self.normalizer.forward(self.tgt[...,6:18],'angel')

        self.losses['rot'], self.batchloss['rot'] = self.mix_masked_mse(pred_angle[...,:6], tgt_angle[...,:6], self.timepad_mask,self.joint_mask)
        self.losses['rot_vel'], self.batchloss['rot_vel'] = self.mix_masked_mse(pred_angle[...,6:12], tgt_angle[...,6:12], self.timepad_mask,self.joint_mask)


    def forward_traj(self):

        pred_root = self.pred[..., :1, :6] #(B,T,1,6)
        tgt_root = self.tgt[..., :1, :6]
        pred_root = self.normalizer.forward(pred_root, 'trans')
        tgt_root = self.normalizer.forward(tgt_root, 'trans')
        self.losses["traj"], self.batchloss["traj"] = self.mix_masked_mse(pred_root[...,:3], tgt_root[...,:3], self.timepad_mask,self.traj_mask)
        self.losses["traj_vel"], self.batchloss["traj_vel"] = self.mix_masked_mse(pred_root[... ,3:6], tgt_root[..., 3:6], self.timepad_mask,self.traj_mask)


    def forward_contact(self):

        feet_vel = self.pred[:, :, self.fids, 3:6]
        
        feet_gt = self.tgt[:, :, self.fids, 3:6]
        feet_h = self.tgt[:, :, self.fids, 1]
        min_value = torch.amin(feet_h, dim=(1, 2))
        ground_feet = feet_h - min_value.unsqueeze(-1).unsqueeze(-1) 
        # contact = target[:,:-1,:,-8:-4] # [b,t,p,4]

        contact = self.foot_detect(feet_gt, ground_feet, 0.001)

        self.losses["FC"], self.batchloss["FC"] = self.mix_masked_mse(feet_vel, torch.zeros_like(feet_vel),self.timepad_mask,contact)




    def foot_detect(self, feet_vel, feet_h, thres):
        velfactor, heightfactor = torch.Tensor([thres, thres, thres, thres]).to(feet_vel.device), torch.Tensor(
            [0.12, 0.05, 0.12, 0.05]).to(feet_vel.device)

        feet_x = (feet_vel[..., 0]) ** 2
        feet_y = (feet_vel[..., 1]) ** 2
        feet_z = (feet_vel[..., 2]) ** 2

        contact = (((feet_x + feet_y + feet_z) < velfactor) & (feet_h < heightfactor)).float()
        return contact
    

def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None, gpmsk: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Reduce squared error over valid time-part locations.

    Args:
        pred: Floating-point predictions of shape ``[B, T, P, D]``.
        target: Tensor matching ``pred`` in shape, dtype, and device.
        mask: Optional valid-frame mask ``[B, T]``; ``True`` includes a frame.
        gpmsk: Optional valid-part mask ``[B, P]``; nonzero entries are combined
            with ``mask``.

    Returns:
        Scalar loss. With no mask this is standard elementwise MSE. With a
        mask, the squared-error sum is divided by the number of selected
        time-part locations, so feature dimension ``D`` remains summed.

    Notes:
        Returns an exact zero tensor when ``gpmsk`` selects no location.
    """
    if mask is None:
        return F.mse_loss(pred, target)

    if mask.dtype != torch.bool:
        mask = mask.bool()
    m = mask[:, :, None,None].to(dtype=pred.dtype)
    if gpmsk is not None:
        gpmsk = gpmsk[:, None, :, None].to(dtype=pred.dtype)
        m = m * gpmsk
        if m.sum() < 1.0:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    diff2 = (pred - target).pow(2) * m
    denom = m.sum().clamp_min(1.0)
    return diff2.sum() / denom

def lse_pool_1d(s: torch.Tensor, alpha: float = 10.0, mask: Optional[torch.Tensor] = None,) -> torch.Tensor:
    """Apply temperature-scaled LogSumExp pooling over valid time.

    Args:
        s: Floating-point scores of shape ``[B, T, P]``.
        alpha: Inverse-temperature scale. The training default ``10`` provides
            a smooth approximation to temporal maximum pooling.
        mask: Optional valid-frame mask of shape ``[B, T]``.

    Returns:
        Pooled scores of shape ``[B, P]`` on the input dtype/device.
    """
    if mask is not None:
        mask = mask[:, :, None]
        if mask.dtype != torch.bool:
            mask = mask.bool()
        neg_inf = torch.finfo(s.dtype).min
        s = s.masked_fill(~mask, neg_inf)
    return torch.logsumexp(alpha * s, dim=1) / alpha


def temporal_tv(p: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute mean absolute temporal variation over valid adjacent frames.

    Args:
        p: Floating-point sequence values of shape ``[B, T]``.
        mask: Optional valid-frame mask of shape ``[B, T]``.

    Returns:
        Scalar total-variation penalty; zero when no adjacent pair is valid.
    """
    dp = (p[:, 1:] - p[:, :-1]).abs()
    if mask is None:
        return dp.mean()
    if mask.dtype != torch.bool:
        mask = mask.bool()
    m = (mask[:, 1:] & mask[:, :-1]).to(dtype=dp.dtype)
    denom = m.sum().clamp_min(1.0)
    return (dp * m).sum() / denom


def floor_loss(p: torch.Tensor, tau: float = 0.7, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Penalize valid probabilities below a confidence floor.

    Args:
        p: Floating-point probabilities of shape ``[B, T]``.
        tau: Confidence floor in probability units. The training default
            ``0.7`` is a model-objective constant, not an evaluation threshold.
        mask: Optional valid-frame mask of shape ``[B, T]``.

    Returns:
        Scalar mean of ``relu(tau - p)`` over selected frames.
    """
    loss = F.relu(tau - p)
    if mask is None:
        return loss.mean()
    if mask.dtype != torch.bool:
        mask = mask.bool()
    m = mask.to(dtype=p.dtype)
    denom = m.sum().clamp_min(1.0)
    return (loss * m).sum() / denom
