from argparse import Namespace
import os
import shutil
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation 
from matplotlib.animation import FFMpegWriter
import yaml
#from pytorch3d import transforms as tr
#from aitviewer.configuration import CONFIG as C
from common.rotation_conversions import *
import torch
import copy
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib import cm
from yacs.config import CfgNode as CN
import torch.nn as nn
from collections import OrderedDict

T2M_KINEMATIC_CHAIN =  [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
t2m_right_hand_chain = [[20, 34, 35, 36], [20, 25, 26, 27], [20, 31, 32, 33], [20, 28, 29, 30], [20, 37, 38, 39]]
t2m_left_hand_chain =  [[21, 43, 44, 45], [21, 46, 47, 48], [21, 40, 41, 42], [21, 49, 50, 51],[21,52, 53, 54]]
R_3d = [[ 0.1423169 , -0.98977099 ,-0.00996439],[ 0.09256356 , 0.00328541 , 0.99570136],[-0.98548358 ,-0.14262747 , 0.09208429]]
lower_red1 = np.array([0, 10, 10])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 50, 50])
upper_red2 = np.array([180, 255, 255])
lower_green = np.array([35, 0, 0])
upper_green = np.array([85, 255, 255])
lower_blue = np.array([100, 0, 0])
upper_blue = np.array([130, 255, 255])

jointgroup = {
    'spin': [3, 6, 9, 12, 15],
    'lhand': [14, 17, 19, 21],
    'rhand': [13, 16, 18, 20],
    'lleg': [2, 5, 8, 11],
    'rleg': [1, 4, 7, 10],
    'rot': [0],
}
spin = jointgroup['spin']
lhand = jointgroup['lhand']
rhand = jointgroup['rhand']
lleg = jointgroup['lleg']
rleg = jointgroup['rleg']
rot = jointgroup['rot']

class Normalizer():
    """Standardize the judge's per-joint 18-channel motion representation.

    Statistics are loaded as ``float32`` tensors with shape ``[22, 18]`` from
    ``mean_std/global_{mean,std}.npy``. Full-motion inputs normally end in
    ``[22, 18]`` with channels ``[global position xyz, global velocity xyz,
    rot6d, rot6d velocity]``. ``forward`` maps physical/features values to
    z-scores and ``backward`` applies the inverse transform. Both return new
    tensors, preserve the input dtype/device through PyTorch promotion rules,
    and move cached statistics to the input device.
    """
    def __init__(self):
        self.mean = 'mean_std/global_mean.npy'
        self.std = 'mean_std/global_std.npy'
        mean = np.load(self.mean)[:22]
        std = np.load(self.std)[:22]
        self.mean = torch.from_numpy(mean).float()
        self.std = torch.from_numpy(std).float()
        # Define slices for different features
        self.slices = {
            'glob': (slice(None), slice(0, 6)),            
            'rot': (slice(None), slice(6, 12)),
            'rotvel': (slice(None), slice(12, 18)),
            'angel': (slice(None), slice(6, 18)),            
            'trans': (0, slice(0, 6)),
            'tranposi':(0, slice(0, 3)),
        }
        self.stats = {}
        for key, idx in self.slices.items():
            self.stats[key + 'mean'] = self.mean[idx]
            self.stats[key + 'std'] = self.std[idx]

    def _process(self, x, key, forward=True):
        self.stats[key + 'mean'] = self.stats[key + 'mean'].to(x.device)
        self.stats[key + 'std'] = self.stats[key + 'std'].to(x.device)
        if forward:
            return (x - self.stats[key + 'mean']) / self.stats[key + 'std']
        else:
            return x * self.stats[key + 'std'] + self.stats[key + 'mean']

    def forward(self, x, key=None):
        self.mean = self.mean.to(x.device)
        self.std = self.std.to(x.device)
        if key is None:
            return (x - self.mean) / self.std
        return self._process(x, key, forward=True)

    def backward(self, x, key=None):
        self.mean = self.mean.to(x.device)
        self.std = self.std.to(x.device)
        if key is None:
            return x * self.std + self.mean
        return self._process(x, key, forward=False)
    
class pvNormalizer():
    """Standardize non-root joint position/velocity features in place.

    Inputs are tensors shaped ``[..., J, C]`` with at least 22 joints. Only
    ``x[..., 1:22, :]`` is changed using ``float32`` statistics from
    ``mean_std/posi_{mean,std}.npy``; joint 0 and joints beyond 21 are retained.
    ``forward`` normalizes and ``backward`` denormalizes. Both mutate and return
    the same tensor.
    """
    def __init__(self):
        self.mean = 'mean_std/posi_mean.npy'
        self.std = 'mean_std/posi_std.npy'
        mean = np.load(self.mean)[1:22]
        std = np.load(self.std)[1:22]
        self.mean = torch.from_numpy(mean).float()
        self.std = torch.from_numpy(std).float()


    def forward(self, x, ):
        self.mean = self.mean.to(x.device)
        self.std = self.std.to(x.device)
        x[..., 1:22, :] = (x[..., 1:22, :] - self.mean) / self.std
        return x

    def backward(self, x, ):
        self.mean = self.mean.to(x.device)
        self.std = self.std.to(x.device)
        x[..., 1:22, :] = x[..., 1:22, :] * self.std + self.mean
        return x

class LocalNormalizer():
    """Normalize non-root local position or velocity channels in place.

    Inputs are tensors shaped ``[..., J, 3]`` with at least 22 joints. The
    statistics cover joints 1--21; joint 0 is unchanged. ``posi_forward`` and
    ``vel_forward`` map their respective physical features to z-scores, mutate
    the supplied tensor, and return that same tensor.
    """
    def __init__(self):
        self.mean = 'mean_std/localposi_mean.npy'
        self.std = 'mean_std/localposi_std.npy'
        mean = np.load(self.mean)[1:22]
        std = np.load(self.std)[1:22]
        mean = torch.from_numpy(mean).float()
        std = torch.from_numpy(std).float()
        self.posimean = mean[..., :3]
        self.velmean = mean[..., 3:6]
        self.posistd = std[..., :3]
        self.velstd = std[..., 3:6]

    def posi_forward(self, x,):
        mean = self.posimean.to(x.device)
        std = self.posistd.to(x.device)
        x[..., 1:22, :] = (x[..., 1:22, :] - mean) / std
        return x
    
    def vel_forward(self, x,):
        mean = self.velmean.to(x.device)
        std = self.velstd.to(x.device)
        x[..., 1:22, :] = (x[..., 1:22, :] - mean) / std
        return x

class LatentNormalizer():
    """Standardize or restore part-latent tensors without mutating the input.

    Inputs are floating-point tensors whose part axis is dimension 2, normally
    ``[B, T, P, D]``. The first ``P`` rows of the saved ``float32`` statistics
    are broadcast over batch and time. ``forward`` maps features to z-scores;
    ``backward`` performs the inverse and both preserve the input device.
    """
    def __init__(self):
        mean = np.load('mean_std/latent_mean.npy')
        std = np.load('mean_std/latent_std.npy')
        self.mean = torch.from_numpy(mean).float()
        self.std = torch.from_numpy(std).float()

    def forward(self, x):
        P = x.shape[2]
        mean = self.mean.to(x.device)[:P]
        std = self.std.to(x.device)[:P]
        x = (x - mean) / std
        return x
    
    def backward(self, x):
        P = x.shape[2]
        mean = self.mean.to(x.device)[:P]
        std = self.std.to(x.device)[:P]
        x = x * std + mean
        return x
    
_C = CN(new_allowed=True)
def default_config() -> CN:
    """
    Get a yacs CfgNode object with the default config values.
    """
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    return _C.clone()
def get_config(config_file: str, merge: bool = True) -> CN:
    """Read a YAML file into a new yacs configuration tree.

    Args:
        config_file: Path to a YAML configuration file.
        merge: Whether to merge into a clone of the default tree. The current
            default tree permits new keys, so either mode accepts project
            configuration fields.

    Returns:
        A newly allocated ``CfgNode``. Mutating it does not mutate the module's
        default configuration.
    """
    if merge:
      cfg = default_config()
    else:
      cfg = CN(new_allowed=True)
    cfg.merge_from_file(config_file)
    return cfg

def load_config(yaml_path):
    with open(yaml_path, 'r') as f:
        cfg_dict = yaml.safe_load(f)
    return Namespace(**cfg_dict)

def animation_multi(joints_list, save_path, kinematic_tree=T2M_KINEMATIC_CHAIN, title=' ', figsize=(10, 10), fps=30, hand=False):
    """Render one or more global-joint sequences as a shared 3D animation.

    Args:
        joints_list: Sequence of array-like motions, one per person, each with
            shape ``[T_i, J, 3]`` in global Cartesian coordinates. All inputs
            are truncated to the shortest ``T_i``; values are not modified.
        save_path: Output animation path understood by Matplotlib/FFmpeg.
        kinematic_tree: Joint-index chains used to draw body bones.
        title: Figure title.
        figsize: Matplotlib figure size in inches.
        fps: Output frame rate in frames per second.
        hand: Whether to append the fixed left/right hand chains. Inputs then
            need the corresponding 55-joint layout.

    Returns:
        ``None``. The animation is written to ``save_path``.

    Notes:
        Coordinates are displayed as ``[x, z, y]``. Axis bounds are derived
        jointly across people, so spatial units are preserved but unlabeled.
    """
    # Truncate to a shared duration so every animation frame is well-defined.
    num_frames = min(joints.shape[0] for joints in joints_list)

    # Matplotlib's vertical display axis receives source y via [x, z, y].
    joints_list = [joints[..., [0, 2, 1]] for joints in joints_list]

    # Wrap long titles without requiring callers to pre-format them.
    title_sp = title.split(' ')
    if len(title_sp) > 20:
        title = '\n'.join([' '.join(title_sp[:10]), ' '.join(title_sp[10:20]), ' '.join(title_sp[20:])])
    elif len(title_sp) > 10:
        title = '\n'.join([' '.join(title_sp[:10]), ' '.join(title_sp[10:])])

    # Create the shared 3D axes.
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    fig.suptitle(title, fontsize=20)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.grid(False)
    ax.axis('off')

    # Extend the body topology only when hand joints are present.
    all_chain = (kinematic_tree + t2m_left_hand_chain + t2m_right_hand_chain) if hand else kinematic_tree

    # Allocate one line per person and kinematic chain.
    lines_list = []
    for joints in joints_list:
        lines = [ax.plot([], [], [], marker=None)[0] for _ in all_chain]
        lines_list.append(lines)

    # Shared bounds make relative positions comparable between people.
    all_joints = np.vstack([joints.reshape(-1, 3) for joints in joints_list])
    ax.set_xlim(np.min(all_joints[:, 0]), np.max(all_joints[:, 0]))
    ax.set_ylim(np.min(all_joints[:, 1]), np.max(all_joints[:, 1]))
    ax.set_zlim(np.min(all_joints[:, 2]), np.max(all_joints[:, 2]))
    ax.view_init(elev=30, azim=-120)

    # Add a gray ground plane.
    minx, maxx = np.min(all_joints[:, 0]), np.max(all_joints[:, 0])
    miny, maxy = np.min(all_joints[:, 1]), np.max(all_joints[:, 1])
    z0 = np.min(all_joints[:, 2])
    verts = [
        [minx, miny, z0],
        [minx, maxy, z0],
        [maxx, maxy, z0],
        [maxx, miny, z0]
    ]
    xy_plane = Poly3DCollection([verts])
    xy_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
    ax.add_collection3d(xy_plane)
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

    # Initialize all artists as empty.
    def init():
        for lines in lines_list:
            for line in lines:
                line.set_data([], [])
                line.set_3d_properties([])
        return [line for lines in lines_list for line in lines]

    # Update every person's skeleton for one frame.
    def update(frame):
        for person_idx, (joints, lines) in enumerate(zip(joints_list, lines_list)):
            for i, chain in enumerate(all_chain):
                if max(chain) >= joints.shape[1]:
                    continue
                coords = joints[frame, chain]
                lines[i].set_data(coords[:, 0], coords[:, 1])
                lines[i].set_3d_properties(coords[:, 2])
        return [line for lines in lines_list for line in lines]

    # Build and save the animation.
    ani = animation.FuncAnimation(fig, update, frames=num_frames, init_func=init,
                                  blit=False, interval=1000/fps, repeat=False)

    writer = FFMpegWriter(fps=fps)
    ani.save(save_path, writer=writer)
    plt.close()
    
def plot_smplx_sequence_animation(joints1,save_path, kinematic_tree, title, figsize=(10, 10), fps=30,hand = False):
    num_frames = joints1.shape[0]

    joints1 = joints1[..., [0, 2, 1]]

    title_sp = title.split(' ')
    if len(title_sp) > 20:
        title = '\n'.join([' '.join(title_sp[:10]), ' '.join(title_sp[10:20]), ' '.join(title_sp[20:])])
    elif len(title_sp) > 10:
        title = '\n'.join([' '.join(title_sp[:10]), ' '.join(title_sp[10:])])

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title("SMPL-X Skeleton Animation")
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")
    fig.suptitle(title, fontsize=20)
    ax.grid(b=False)

    all_chain = (kinematic_tree + t2m_left_hand_chain + t2m_right_hand_chain) if hand else kinematic_tree
    # Allocate one line per kinematic chain.
    lines1 = [ax.plot([], [], [], 'bo-')[0] for _ in all_chain]
    all_joints = joints1.reshape(-1, 3)
    ax.set_xlim(np.min(all_joints[:, 0]), np.max(all_joints[:, 0]))
    ax.set_ylim(np.min(all_joints[:, 1]), np.max(all_joints[:, 1]))
    ax.set_zlim(np.min(all_joints[:, 2]), np.max(all_joints[:, 2]))
    #ax.view_init(elev=15, azim=-90)
    def init():
        for line in lines1 :
            line.set_data([], [])
            line.set_3d_properties([])
        return lines1 

    def update(frame):
        for i, chain in enumerate(all_chain):
            if max(chain) >= joints1.shape[1]:
                continue
            coords1 = joints1[frame, chain]
            lines1[i].set_data(coords1[:, 0], coords1[:, 1])
            lines1[i].set_3d_properties(coords1[:, 2])

        return lines1 


    ani = animation.FuncAnimation(fig, update, frames=num_frames, init_func=init,
                                  blit=False, interval=1000/fps, repeat=False)

    writer = FFMpegWriter(fps=fps)
    ani.save(save_path, writer=writer)
    plt.close()


def animation_2P(joints1, joints2,save_path, kinematic_tree, title, figsize=(10, 10), fps=30,hand = False):
    num_frames = min(joints1.shape[0], joints2.shape[0])

    joints1 = joints1[..., [0, 2, 1]]
    joints2 = joints2[..., [0, 2, 1]]

    title_sp = title.split(' ')
    if len(title_sp) > 20:
        title = '\n'.join([' '.join(title_sp[:10]), ' '.join(title_sp[10:20]), ' '.join(title_sp[20:])])
    elif len(title_sp) > 10:
        title = '\n'.join([' '.join(title_sp[:10]), ' '.join(title_sp[10:])])

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    fig.suptitle(title, fontsize=20)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.grid(False)
    ax.axis('off')
    all_chain = (kinematic_tree + t2m_left_hand_chain + t2m_right_hand_chain) if hand else kinematic_tree
    lines1 = [ax.plot([], [], [], color='b', marker=None)[0] for _ in all_chain]
    lines2 = [ax.plot([], [], [], color='r', marker=None)[0] for _ in all_chain]
    
    all_joints = np.vstack([joints1.reshape(-1, 3), joints2.reshape(-1, 3)])
    ax.set_xlim(np.min(all_joints[:, 0]), np.max(all_joints[:, 0]))
    ax.set_ylim(np.min(all_joints[:, 1]), np.max(all_joints[:, 1]))
    ax.set_zlim(np.min(all_joints[:, 2]), np.max(all_joints[:, 2]))
    ax.view_init(elev=30, azim=-120)

    minx, maxx = np.min(all_joints[:, 0]), np.max(all_joints[:, 0])
    miny, maxy = np.min(all_joints[:, 1]), np.max(all_joints[:, 1])
    z0 = np.min(all_joints[:, 2])  

    verts = [
        [minx, miny, z0],
        [minx, maxy, z0],
        [maxx, maxy, z0],
        [maxx, miny, z0]
    ]
    xy_plane = Poly3DCollection([verts])
    xy_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
    ax.add_collection3d(xy_plane)
    # Hide the xz/yz walls and retain only the gray xy plane.
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    # Display only the xy plane at z=0.

    def init():
        for line in lines1 + lines2:
            line.set_data([], [])
            line.set_3d_properties([])
        return lines1 + lines2

    def update(frame):
        for i, chain in enumerate(all_chain):
            if max(chain) >= joints1.shape[1]:
                continue
            coords1 = joints1[frame, chain]
            lines1[i].set_data(coords1[:, 0], coords1[:, 1])
            lines1[i].set_3d_properties(coords1[:, 2])

            coords2 = joints2[frame, chain]
            lines2[i].set_data(coords2[:, 0], coords2[:, 1])
            lines2[i].set_3d_properties(coords2[:, 2])

        return lines1 + lines2

    ani = animation.FuncAnimation(fig, update, frames=num_frames, init_func=init,
                                  blit=False, interval=1000/fps, repeat=False)

    writer = FFMpegWriter(fps=fps)
    ani.save(save_path, writer=writer)
    plt.close()






def axis2rot6dnp(axis):
    pose = torch.from_numpy(axis)
    mat = axis_angle_to_matrix(pose)
    d6 = matrix_to_rotation_6d(mat)
    return d6.cpu().numpy()


def rot6d2axisnp(rot6d):
    pose = torch.from_numpy(rot6d)
    mat = rotation_6d_to_matrix(pose)
    axis = matrix_to_axis_angle(mat)
    return axis.cpu().numpy()

def axis2rot6dtor(axis):

    mat = axis_angle_to_matrix(axis)
    d6 = matrix_to_rotation_6d(mat)
    return d6


def rot6d2axistor(rot6d):
    mat = rotation_6d_to_matrix(rot6d)
    axis = matrix_to_axis_angle(mat)
    return axis

def plot_traj(GT_list, PRE_list, align=False, pixel_size=512, color_min=0.05, save_path=None, color=None):
    """
    Plot comparison of multiple trajectories with temporal color gradients.
    
    GT_list: list of ground-truth trajectories, each array shape (T, 2).
    PRE_list: list of predicted trajectories, each array shape (T, 2).
    align: whether to align PRE start to GT start for paired trajectories.
    pixel_size: figure size in pixels.
    color_min: start of colormap gradient (0-1), end is 1.
    save_path: if provided, save figure to this path; otherwise show.
    """
    assert isinstance(GT_list, (list, tuple)) and isinstance(PRE_list, (list, tuple)), \
        "GT_list and PRE_list must be lists or tuples."

    # Nothing to plot if both empty
    if not GT_list and not PRE_list:
        return

    # If both have entries, enforce equal length
    if GT_list and PRE_list:
        assert len(GT_list) == len(PRE_list), \
            f"GT_list and PRE_list must have the same length, got {len(GT_list)} vs {len(PRE_list)}"


    N = max(len(GT_list), len(PRE_list))


    cmap_names = ['Blues', 'Reds', 'Greens', 'Purples', 'Oranges']
    if color is not None:
        cmap_names = [color] 

    dpi = 100
    figsize = (pixel_size / dpi, pixel_size / dpi)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    all_coords = []

    for idx in range(N):

        name = cmap_names[idx % len(cmap_names)]
        cmap_member = cm.get_cmap(name)


        if idx < len(GT_list):
            gt = GT_list[idx]
            T = gt.shape[0]
            gradient = np.linspace(color_min, 1, T)
            gt_colors = cmap_member(gradient)

            for t in range(T - 1):
                ax.plot(gt[t:t+2, 0], gt[t:t+2, 1], color=gt_colors[t], linewidth=2)
            # mark start/end
            ax.scatter(gt[0, 0], gt[0, 1], marker='^', s=50, c=[gt_colors[0]], edgecolors='k', zorder=3)
            ax.scatter(gt[-1, 0], gt[-1, 1], marker='s', s=50, c=[gt_colors[-1]], edgecolors='k', zorder=3)
            all_coords.append(gt)


        if idx < len(PRE_list):
            pre = PRE_list[idx]
            if align and idx < len(GT_list):
                pre = pre - pre[0] + GT_list[idx][0]
            T_pre = pre.shape[0]
            gradient_pre = np.linspace(color_min, 1, T_pre)
            pre_colors = cmap_member(gradient_pre)

            ax.scatter(pre[:, 0], pre[:, 1], c=pre_colors, s=10, marker='o', zorder=2)
            all_coords.append(pre)

    # Styling
    ax.axis('off')
    ax.set_aspect('equal')

    # Compute plot limits
    merged = np.vstack(all_coords)
    x_min, x_max = merged[:, 0].min(), merged[:, 0].max()
    y_min, y_max = merged[:, 1].min(), merged[:, 1].max()
    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
    half = max(x_max - x_min, y_max - y_min) / 2
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close(fig)
    else:
        plt.show()
        

def error_path_distance(true_seq, pred,t):
    # Match the predicted point to the nearest point on the reference path.
    dists = np.linalg.norm(true_seq - pred, axis=1)
    t_nearest = np.argmin(dists)
    loss1 = dists[t_nearest]
    # Accumulate reference-path distance from t_nearest to t.
    if t_nearest < t:
        # Walk forward along the reference path.
        path = true_seq[t_nearest:t+1]
        loss2 = np.sum(np.linalg.norm(path[1:] - path[:-1], axis=1))
    elif t_nearest > t:
        # Walk backward along the reference path.
        path = true_seq[t:t_nearest+1]
        loss2 = np.sum(np.linalg.norm(path[1:] - path[:-1], axis=1))
    else:
        loss2 = 0.0
    return  loss1, loss2, loss1 + loss2




def measure_metric(GT, PRE, align_start=True, watch=False):

    assert len(GT) == len(PRE), \
        f"GT and PRE must have the same length, got {len(GT)} vs {len(PRE)}"
    if watch:
        plot_traj(GT, PRE, align=align_start)
    N = len(GT)
    T, D = GT[0].shape

    if align_start:
        PRE_aligned = [pre - pre[0] + gt[0] for gt, pre in zip(GT, PRE)]
    else:
        PRE_aligned = PRE

    metrics_time = []  # Eight metrics per frame.
    for t in range(T):
        de1_sum = de2_sum = losum_sum = 0.0
        mse_sum = eucl_sum = 0.0
        vector_err_sum = amp_err_sum = dir_err_sum = 0.0

        for gt_traj, pre_traj in zip(GT, PRE_aligned):
            gt = gt_traj[t]
            pre = pre_traj[t]

            los1, los2, losum = error_path_distance(gt_traj, pre_traj, t)
            de1_sum   += los1
            de2_sum   += los2
            losum_sum += losum

            diff = gt - pre
            mse_sum += np.sum(diff**2)
            eucl_sum += np.linalg.norm(diff)

            # Velocity-vector error is undefined for the final frame.
            if t < T - 1:
                vgt  = gt_traj[t+1] - gt
                vpre = pre_traj[t+1] - pre
                n1   = np.linalg.norm(vgt)
                n2   = np.linalg.norm(vpre)

                vector_err_sum += np.linalg.norm(vgt - vpre)
                amp_err_sum    += abs(n1 - n2)

                if n1 < 1e-6 or n2 < 1e-6:
                    dir_err = 0.0
                else:
                    u1 = vgt / n1
                    u2 = vpre / n2
                    dir_err = np.linalg.norm(u1 - u2)
                dir_err_sum += dir_err

        # Average across N trajectories to obtain the metrics at time t.
        metrics_time.append([
            dir_err_sum   / N,
            de1_sum       / N,
            de2_sum       / N,
            losum_sum     / N,
            mse_sum       / N,
            eucl_sum      / N,
            vector_err_sum/ N,
            amp_err_sum   / N,
        ])

    # Average once more over time.
    metrics_time = np.array(metrics_time)       # shape (T, 8)
    mean_metrics = metrics_time.mean(axis=0)    # shape (8,)

    # Package metrics in the established output order.
    keys = [
        'direction_error', 'LMR1', 'LMR2', 'LMRSum',
        'Total MSE', 'MeanEuclDis', 'vector_error', 'amp_error'
    ]
    # results = {k: round(v, 6) for k, v in zip(keys, mean_metrics)}
    results = {k: v for k, v in zip(keys, mean_metrics)}
    # Preserve the historical display order if printing is re-enabled.
    # for k in ['Total MSE', 'MeanEuclDis', 'LMR1', 'LMR2',
    #           'LMRSum', 'vector_error', 'amp_error', 'direction_error']:
    #     print(f"{k}: {results[k]}")

    return results


def create_padding_mask_from_lengths(lengths, max_len = None):

    batch_size = lengths.size(0)
    if max_len is None:
        max_len = int(lengths.max().item())

    seq_range = torch.arange(0, max_len, device=lengths.device).unsqueeze(0).expand(batch_size, -1)

    mask = seq_range < lengths.unsqueeze(1)
    return mask




def nprocess_motion(motion,smpl_model):
    B,T = motion['pose'].shape[:2]
    assert motion['pose'].shape[2] == 21, "Pose shape mismatch"
    joints = smpl_model.forward(    body_pose=motion['pose'].reshape(B*T,-1),
                            global_orient=motion['rot'].reshape(B*T,3),
                            transl=motion['trans'].reshape(B*T,3),
                                )
    # print(joints.shape, joints.dtype)
    position = joints[:,:22].reshape(B,T,22,3) #(B*T,22,3)
    vel = torch.cat([position[:,1:] - position[:,:-1],torch.zeros_like(position[:,:1])],dim=1)
    rotvel = torch.cat([motion['d6'][:,1:] - motion['d6'][:,:-1],torch.zeros_like(motion['d6'][:,:1])],dim=1)
    all = torch.cat([position,vel,motion['d6'],rotvel],dim=-1) #(B,T,J,12) 
    return all

def split_motion(trans, rot, smpl_model, joint_num):#(B,T,3+132) 22*6=132
    """Convert root translation and joint rot6d into judge motion features.

    Args:
        trans: Floating-point tensor of root translations shaped ``[B, T, 3]``
            in the SMPL model's global Cartesian frame and length unit.
        rot: Floating-point tensor shaped ``[B, T, joint_num * 6]`` containing
            joint rotations in root-first order.
        smpl_model: Callable body model accepting flattened axis-angle
            ``body_pose``, root ``global_orient``, and ``transl`` and returning
            global joints.
        joint_num: Number of joints encoded by ``rot``; current judge paths use
            22 (root plus 21 body joints).

    Returns:
        Tensor shaped ``[B, T, 22, 12]`` on the input device. Channels are
        ``[global_position_xyz, frame_difference_velocity_xyz, rot6d,
        frame_difference_rot6d]``. Difference features use ``x[t+1]-x[t]``
        and append a zero final frame, so they are per-frame displacements,
        not divided by seconds. Inputs are not mutated.
    """
    B,T = rot.shape[:2]
    J = joint_num
    motion = {}
    motion['trans'] = trans
    pose = rot6d2axistor(rot.reshape(B,T,J,6))# ->(B,T,J,3)
    motion['rot'] = pose[:,:,0]#(B,T,3)
    motion['pose'] = pose[:,:,1:]#(B,T,J-1,3)
    motion['d6'] = rot.reshape(B,T,-1,6)#(B,T,J,6)
    np_motion = nprocess_motion(motion,smpl_model)
    return np_motion


def set_requires_grad(nets, requires_grad=False):
    """Set requies_grad for all the networks.

    Args:
        nets (nn.Module | list[nn.Module]): A list of networks or a single
            network.
        requires_grad (bool): Whether the networks require gradients or not
    """
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad

def align_forward(data):  # Preserve pitch while aligning forward to +z.
    
    R_current = rotation_6d_to_matrix(data[...,0,:])  # (..., 3, 3), tensor
    # Compute target_z for each matrix in R_current
    # (..., )
    xznorm = torch.norm(R_current[..., [0, 2], 2], dim=-1)
    target_z = torch.stack([torch.zeros_like(xznorm), R_current[..., 1, 2], xznorm], dim=-1)  # (..., 3)
    target_x = torch.tensor([1.0, 0.0, 0.0], device=R_current.device).expand_as(target_z)
    target_y = torch.cross(target_z, target_x, dim=-1)
    # Flip y and z if needed
    flip_mask = target_y[..., 1] < 0
    target_y[flip_mask] = -target_y[flip_mask]
    target_z[flip_mask] = -target_z[flip_mask]
    R_target = torch.stack([target_x, target_y, target_z], dim=-1)  # (..., 3, 3)
    data[...,0,:] = matrix_to_rotation_6d(R_target)
    return data


def get_local_joints(gp, rot ):
    '''Get local joint positions'''
    #rot (B,T,1,6) gp (B,T,J,3)
    B, T, J, D = gp.shape
    R_current = rotation_6d_to_matrix(rot[..., 0, :])  # (B, T, 3, 3)

    targetrot = torch.tensor([[1.0, 0.0, 0.0],[0.0, 1.0, 0.0],[0.0, 0.0, 1.0]]).to(rot.device).expand_as(R_current)# (B, T, 3, 3)

    R_rel = torch.matmul(targetrot.transpose(-1, -2), R_current)  # (B, T, 3, 3)

    gp_rot = torch.einsum('btij,btkj->btki', R_rel, gp)  # (B, T, J, 3)
    gp_rel = gp_rot - gp_rot[:, :, 0:1, :]  # (B, T, J, 3)
    return gp_rel

def remove_first_prefix(state_dict):
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        # Remove exactly the first dotted namespace component.
        new_key = k.split('.', 1)[1] if '.' in k else k
        new_state_dict[new_key] = v
    return new_state_dict

def compute_mse_loss(pred, target, timepad_mask, group_mask=None,weight=1.0):
        """Compute feature MSE over unpadded frames and selected parts.

        Args:
            pred: Floating-point prediction shaped ``[B, T, P, D]``.
            target: Tensor with the same shape, dtype, units, and device as
                ``pred``.
            timepad_mask: Boolean-compatible tensor shaped ``[B, T]`` where
                ``True`` marks padding and ``False`` marks a valid frame.
            group_mask: Optional part selector for the ``P`` axis. Selected
                parts receive ``weight`` and unselected parts receive zero.
            weight: Multiplicative value assigned to selected parts. Because
                the reduction divides by the sum of part weights, a uniform
                nonzero value changes selection but not the final scale.

        Returns:
            ``(loss, loss_batch)``: a scalar mean over all valid batch frames
            and a tensor shaped ``[B]`` with per-sample means. If the complete
            batch is padding, both outputs are zero on ``pred.device``.

        Notes:
            The function does not mutate its inputs. A sample with no valid
            frames can produce a non-finite per-sample value unless the entire
            batch is padding; callers should avoid empty individual samples.
        """
        diff = (pred - target) ** 2  # (B,T,P,D)
        diff = diff.mean(dim=-1)  # (B,T,P)
        if group_mask is not None:
            assert diff.dim() == 3
            mask = torch.zeros_like(group_mask, dtype=torch.float32, device=pred.device)  # (P,)
            mask[group_mask] = weight
            diff = diff * mask.unsqueeze(1)  # (B,T,P)
            diff = diff.sum(dim=-1) / mask.sum(dim=-1).unsqueeze(-1)  # (B,T)
        else:
            diff = diff.mean(dim=-1) if diff.dim() == 3 else diff  # (B,T)
        mask = timepad_mask == False
        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device), torch.zeros(pred.shape[0], device=pred.device)
        diff = diff * mask  
        loss = diff.sum() / mask.sum()
        loss_batch = diff.sum(dim=(-1)) / mask.sum(dim=(-1))
        return loss, loss_batch

def random_replace_traj(B,sizes,prob,thres=0.8):
        sizemask = sizes < thres  #(B,)
        mask = torch.bernoulli(torch.full((B,), prob, device=sizes.device, dtype=torch.float32)).bool()  # True selects replacement.
        mask = mask | sizemask  # Short trajectories are always replaced.
        return mask

def get_optimizer(model, lr: float, weight_decay: float, spical_decay_keys: list = []) -> torch.optim.Optimizer:
    # Accept either one model or a collection of models.
    if not isinstance(model, (list, tuple)):
        models = [model]
    else:
        models = model

    norm_param_ids = set()
    for m in models:
        for module in m.modules():
            if isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.GroupNorm)):
                for p in module.parameters(recurse=False):
                    norm_param_ids.add(id(p))

    decay_params = []
    no_decay_params = []

    for m in models:
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            is_bias = name.endswith(".bias")
            is_norm = id(p) in norm_param_ids
            is_special = any(key in name for key in spical_decay_keys)
            if is_bias or is_norm or is_special:
                no_decay_params.append(p)
            else:
                decay_params.append(p)

    optimizer = torch.optim.Adam(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.999),
    )
    return optimizer


def align_start(data, trans):
    """Canonicalize initial root yaw and horizontal translation.

    Args:
        data: Floating-point joint rotations shaped ``[B, T, J, 6]`` in
            root-first rot6d layout.
        trans: Matching root translations shaped ``[B, T, 3]`` in global
            Cartesian coordinates. Axis 1 is vertical and axes 0/2 are ground.

    Returns:
        ``(rot_aligned, trans_aligned)`` with the same shapes, dtype, and device
        as the inputs. A single rigid rotation derived from frame-0 root
        orientation aligns its horizontal forward component to ``+z`` while
        retaining pitch. The same transform is applied to every translation,
        then frame-0 ``x/z`` is moved to zero; vertical translation is retained.
        Both outputs are clones and the inputs are not mutated.
    """

    assert data.dim() == 4 and data.size(-1) == 6
    B, T, J, _ = data.shape
    assert trans.shape == (B, T, 3)

    data = data.clone()
    trans = trans.clone()

    # root rotation matrices (this is also the global orientation of the body)
    R_root = rotation_6d_to_matrix(data[:, :, 0, :])   # (B,T,3,3)
    R0 = R_root[:, 0]                                  # (B,3,3)

    # Build target root orientation ONLY from frame 0:
    # keep pitch (y component of forward), align yaw so forward -> +z.
    fwd0 = R0[..., :, 2]                                # (B,3), forward at t=0
    xznorm = torch.norm(fwd0[..., [0, 2]], dim=-1)       # (B,)

    target_z0 = torch.stack([
        torch.zeros_like(xznorm),
        fwd0[..., 1],
        xznorm
    ], dim=-1)                                          # (B,3)

    target_x0 = torch.tensor([1.0, 0.0, 0.0], device=R0.device, dtype=R0.dtype).expand_as(target_z0)
    target_y0 = torch.cross(target_z0, target_x0, dim=-1)

    # ensure y points upward
    flip = target_y0[..., 1] < 0
    target_y0 = target_y0.clone()
    target_z0 = target_z0.clone()
    target_y0[flip] = -target_y0[flip]
    target_z0[flip] = -target_z0[flip]

    R_tgt0 = torch.stack([target_x0, target_y0, target_z0], dim=-1)  # (B,3,3)

    R_align0 = torch.matmul(R_tgt0, R0.transpose(-1, -2))            # (B,3,3)

    R_root_aligned = torch.matmul(R_align0[:, None, :, :], R_root)   # (B,T,3,3)
    data[:, :, 0, :] = matrix_to_rotation_6d(R_root_aligned)

    trans_aligned = torch.matmul(R_align0[:, None, :, :], trans.unsqueeze(-1)).squeeze(-1)  # (B,T,3)

    trans_aligned[:, :, [0, 2]] -= trans_aligned[:, 0:1, [0, 2]]

    return data, trans_aligned


def align_start_full_joints(motion, timemask=None):
    """Canonicalize full-joint motion from the frame-0 root transform.

    Args:
        motion: Floating-point tensor shaped ``[B, T, J, D]``, ``D >= 12``,
            with channels ``0:3=global position``, ``3:6=global velocity``, and
            ``6:12=rot6d``. Joint 0 is the root; axis 1 is vertical.
        timemask: Optional Boolean-compatible mask shaped ``[B, T]`` where
            ``True`` marks valid frames. Values at ``False`` frames are copied
            back exactly from ``motion``.

    Returns:
        A cloned tensor with the same shape, dtype, and device. All joint
        rotations, positions, and velocities receive one frame-0-root-derived
        rigid rotation; horizontal positions are translated so root ``x/z`` at
        frame 0 is zero. Remaining channels are unchanged and the input is not
        mutated.
    """
    assert motion.dim() == 4 and motion.size(-1) >= 12
    B, T, J, _ = motion.shape

    if timemask is not None:
        assert timemask.shape == (B, T)
        timemask = timemask.bool()

    motion_in = motion
    motion = motion.clone()

    rot6d = motion[..., 6:12]  # [B,T,J,6]
    pos = motion[..., 0:3]     # [B,T,J,3]
    vel = motion[..., 3:6]     # [B,T,J,3]

    R_all = rotation_6d_to_matrix(rot6d.reshape(B, T * J, 6)).reshape(B, T, J, 3, 3)
    R_root0 = R_all[:, 0, 0]  # [B,3,3]

    # Use root forward at frame0 to construct the target orientation.
    fwd0 = R_root0[..., :, 2]  # [B,3]
    xznorm = torch.norm(fwd0[..., [0, 2]], dim=-1)
    target_z0 = torch.stack(
        [torch.zeros_like(xznorm), fwd0[..., 1], xznorm],
        dim=-1,
    )
    target_x0 = torch.tensor([1.0, 0.0, 0.0], device=R_root0.device, dtype=R_root0.dtype).expand_as(target_z0)
    target_y0 = torch.cross(target_z0, target_x0, dim=-1)

    flip = target_y0[..., 1] < 0
    target_y0 = target_y0.clone()
    target_z0 = target_z0.clone()
    target_y0[flip] = -target_y0[flip]
    target_z0[flip] = -target_z0[flip]

    R_tgt0 = torch.stack([target_x0, target_y0, target_z0], dim=-1)  # [B,3,3]
    R_align0 = torch.matmul(R_tgt0, R_root0.transpose(-1, -2))        # [B,3,3]

    R_aligned = torch.matmul(R_align0[:, None, None, :, :], R_all)  # [B,T,J,3,3]
    rot6d_aligned = matrix_to_rotation_6d(R_aligned.reshape(B, T * J, 3, 3)).reshape(B, T, J, 6)

    pos_aligned = torch.matmul(R_align0[:, None, None, :, :], pos.unsqueeze(-1)).squeeze(-1)
    vel_aligned = torch.matmul(R_align0[:, None, None, :, :], vel.unsqueeze(-1)).squeeze(-1)

    # Remove frame0 root x/z offset for the full body.
    root0_xz = pos_aligned[:, 0:1, 0:1, [0, 2]]  # [B,1,1,2]
    pos_aligned[..., [0, 2]] -= root0_xz

    motion[..., 0:3] = pos_aligned
    motion[..., 3:6] = vel_aligned
    motion[..., 6:12] = rot6d_aligned

    if timemask is not None:
        valid = timemask[:, :, None, None]
        motion = torch.where(valid, motion, motion_in)

    return motion

def clear_folder(folder_path):
    if os.path.exists(folder_path):
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                removed = False
                last_err = None
                for _ in range(5):
                    try:
                        shutil.rmtree(file_path)
                        removed = True
                        break
                    except OSError as e:
                        last_err = e
                        time.sleep(0.2)
                if not removed:
                    print(f"[clear_folder] skip removing '{file_path}': {last_err}")
