"""Derived MotionLab loaders and feature transforms for MotionFix edit pairs.

This compatibility module reads the legacy MotionFix joblib database, constructs
paired source/target feature dictionaries, replicate-pads them through the matching
collator, and can reconstruct 22-joint SMPLH motion for rendering. It belongs to the
broader derived MotionLab data stack; Custom138/Custom242 event-cache training uses
separate dataset modules.
"""

import os
import logging
import random
import joblib
import json

import numpy as np
import torch
import pytorch_lightning as pl
import smplx

from tqdm import tqdm
from os.path import exists, join
from pathlib import Path
from typing import List, Dict
from omegaconf import DictConfig
from einops import rearrange

from smplx.joint_names import JOINT_NAMES
from torch import Tensor
from torch.nn.functional import pad
from torch.utils.data import DataLoader, Dataset
from pytorch_lightning import LightningDataModule

from rfmotion.data.humanml.common.skeleton import Skeleton
from rfmotion.data.humanml.common.quaternion import cont6d_to_matrix
from rfmotion.data.tools.collate import collate_batch_last_padding
from rfmotion.data.sampling.custom_batch_sampler import CustomBatchSamplerV4
from rfmotion.utils.genutils import DotDict, cast_dict_to_tensors, extract_data_path, to_tensor, freeze
from rfmotion.utils.smpl_fast import smpl_forward_fast
from rfmotion.tools.transforms3d import change_for, local_to_global_orient, transform_body_pose, remove_z_rot, rot_diff, get_z_rot, canonicalize_rotations,  apply_rot_delta, remove_z_rot, get_z_rot, change_for
from rfmotion.tools.geometry import matrix_to_euler_angles, matrix_to_rotation_6d
from rfmotion.models.tools.tools import pack_to_render


# A logger for this file
log = logging.getLogger(__name__)

def read_json(p):
    with open(p, 'r') as fp:
        json_contents = json.load(fp)
    return json_contents

SMPL_BODY_CHAIN = [-1,  0,  0,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  9,  9, 12, 13, 14,
        16, 17, 18, 19, 20, 22, 23, 20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34,
        35, 21, 37, 38, 21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50]

kinematic_chain = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]

t2m_raw_offsets = np.array([[0,0,0],
                           [1,0,0],
                           [-1,0,0],
                           [0,1,0],
                           [0,-1,0],
                           [0,-1,0],
                           [0,1,0],
                           [0,-1,0],
                           [0,-1,0],
                           [0,1,0],
                           [0,0,1],
                           [0,0,1],
                           [0,1,0],
                           [1,0,0],
                           [-1,0,0],
                           [0,0,1],
                           [0,-1,0],
                           [0,-1,0],
                           [0,-1,0],
                           [0,-1,0],
                           [0,-1,0],
                           [0,-1,0]])


class MotionFixDataset(Dataset):
    """Expose paired MotionFix motions as named source/target features.

    Args:
        data: List of sample mappings. Each contains ``motion_source`` and
            ``motion_target`` dictionaries, edit ``text``, numeric ``split``, and
            ``id``. Motion dictionaries provide the raw fields required by
            ``load_feats`` (commonly rotations, translation, and joint positions).
        n_body_joints: Leading SMPL joints retained by joint-based features.
        stats_file: NumPy pickle-backed statistics mapping. Each feature entry may
            provide ``mean/std/min/max`` arrays.
        norm_type: Feature normalization selector used by :meth:`normalize_feats`.
        smplh_path: Compatibility path retained by the constructor.
        rot_repr: Rotation output representation, conventionally ``"6d"``.
        load_feats: Ordered feature names registered in ``_feat_get_methods``.
        text_augment_db: Optional mapping from canonical edit text to paraphrases;
            augmentation is sampled only for training split ``0``.

    Notes:
        ``nfeats`` is a list of per-feature widths in ``load_feats`` order, not one
        summed scalar. Metadata reports a fixed 30-fps frame rate.
    """

    def __init__(self, data: list, n_body_joints: int,
                 stats_file: str, norm_type: str = 'std',
                 smplh_path: str = None, rot_repr: str = "6d",
                 load_feats: List[str] = None,
                 text_augment_db: Dict[str, List[str]] = None):

        self.data = data
        self.norm_type = norm_type
        self.rot_repr = rot_repr
        self.load_feats = load_feats
        self.text_augment_db = text_augment_db
        self.name = "motionfix"
        
        # self.seq_parser = SequenceParserAmass(self.cfg)
        # bm = smplx.create(model_path=smplh_path, model_type='smplh', ext='npz')



        # self.body_model = smplx.SMPLHLayer(f'{smplh_path}/smplh',
        #                                    model_type='smplh',
        #                                    gender='neutral',
        #                                    ext='npz').eval();
        # setattr(smplx.SMPLHLayer, 'smpl_forward_fast', smpl_forward_fast)
        # freeze(self.body_model)

        self.body_chain = torch.tensor(SMPL_BODY_CHAIN)
        stat_path = join(stats_file)
        self.stats = None
        self.n_body_joints = n_body_joints
        self.joint_idx = {name: i for i, name in enumerate(JOINT_NAMES)}
        if exists(stat_path):
            stats = np.load(stat_path, allow_pickle=True)[()]
            self.stats = cast_dict_to_tensors(stats)
        self._feat_get_methods = {
            "body_transl": self._get_body_transl,
            "body_transl_z": self._get_body_transl_z,
            "body_transl_delta": self._get_body_transl_delta,
            "body_transl_delta_pelv": self._get_body_transl_delta_pelv,
            "body_transl_delta_pelv_xy": self._get_body_transl_delta_pelv_xy,
            "body_transl_delta_pelv_xy_wo_z": self._get_body_transl_delta_pelv_xy_wo_z,
            "body_orient": self._get_body_orient,
            "body_orient_xy": self._get_body_orient_xy,
            "body_orient_delta": self._get_body_orient_delta,
            "z_orient_delta": self._get_z_orient_delta,
            "body_pose": self._get_body_pose,
            "body_pose_delta": self._get_body_pose_delta,

            "body_joints": self._get_body_joints,
            "body_joints_rel": self._get_body_joints_rel,
            "body_joints_local_wo_z_rot": self._get_body_joints_local_wo_z_rot,
            "body_joints_vel": self._get_body_joints_vel,
            "joint_global_oris": self._get_joint_global_orientations,
            "joint_ang_vel": self._get_joint_angular_velocity,
            "wrists_ang_vel": self._get_wrists_angular_velocity,
            "wrists_ang_vel_euler": self._get_wrists_angular_velocity_euler,
        }
        self._meta_data_get_methods = {
            "framerate": self._get_framerate,
            "dataset_name": lambda _: self.name, 
        }
        self.nfeats = self.get_features_dimentionality()

    @classmethod
    def load_and_instantiate(cls, datapath: str, debug, smplh_path, **kwargs):
        """Load a joblib database and instantiate its declared data splits.

        Args:
            datapath: Joblib mapping from sample ID to MotionFix record. A sibling
                ``splits.json`` supplies ``train`` and ``val`` ID lists; remaining
                IDs become test records.
            debug: Compatibility flag accepted but unused here.
            smplh_path: SMPLH model directory used to create the shared layer.
            **kwargs: Dataset constructor arguments other than ``data``.

        Returns:
            Mapping ``{"train": dataset, "val": dataset, "test": dataset}``.
            Loaded NumPy arrays are recursively converted to CPU float32 tensors,
            while existing tensor dtypes are retained.
        """
        body_model = smplx.SMPLHLayer(f'{smplh_path}',
                                           model_type='smplh',
                                           gender='neutral',
                                           ext='npz').eval();
        setattr(smplx.SMPLHLayer, 'smpl_forward_fast', smpl_forward_fast)
        freeze(body_model)

        ds_db_path = Path(datapath)
        log.info(f'...Loading data from {ds_db_path}...')
        dataset_dict_raw = joblib.load(ds_db_path)
        log.info(f'Loaded data from {ds_db_path}.')

        #dataset_dict_raw = cast_dict_to_tensors(dataset_dict_raw)
        #for k, v in dataset_dict_raw.items():
        #    
        #    if len(v['motion_source']['rots'].shape) > 2:
        #        rots_flat_rfmotion = v['motion_source']['rots'].flatten(-2).float()
        #        dataset_dict_raw[k]['motion_source']['rots'] = rots_flat_rfmotion
        #    if len(v['motion_target']['rots'].shape) > 2:
        #        rots_flat_tgt = v['motion_target']['rots'].flatten(-2).float()
        #        dataset_dict_raw[k]['motion_target']['rots'] = rots_flat_tgt

        #    for mtype in ['motion_source', 'motion_target']:
            
        #        rots_can, trans_can = cls._canonica_facefront(v[mtype]['rots'],
        #                                                       v[mtype]['trans']
        #                                                       )
        #        dataset_dict_raw[k][mtype]['rots'] = rots_can
        #        dataset_dict_raw[k][mtype]['trans'] = trans_can
        #        seqlen, jts_no = rots_can.shape[:2]
        #        
        #        rots_can_rotm = transform_body_pose(rots_can,
        #                                           'aa->rot')
                # self.body_model.batch_size = seqlen * jts_no

        #        jts_can_ds = body_model.smpl_forward_fast(transl=trans_can,
        #                                         body_pose=rots_can_rotm[:, 1:],
        #                                     global_orient=rots_can_rotm[:, :1])

        #       jts_can = jts_can_ds.joints[:, :22]
        #        dataset_dict_raw[k][mtype]['joint_positions'] = jts_can

        data_dict = cast_dict_to_tensors(dataset_dict_raw)

        # add id fiels in order to turn the dict into a list without loosing it
        # random.seed(self.preproc.split_seed)
        splits = read_json(f'{os.path.dirname(datapath)}/splits.json')
        id_split_dict = {}
        data_ids = list(data_dict.keys())
        for id_sample in data_ids:
            if id_sample in splits['train']:
                id_split_dict[id_sample] = 0
            elif id_sample in splits['val']:
                id_split_dict[id_sample] = 1
            else:
                id_split_dict[id_sample] = 2

        for k, v in data_dict.items():
            v['id'] = k
            v['split'] = id_split_dict[k]
        return {
            'train': cls([v for k, v in data_dict.items()
                          if id_split_dict[k] == 0], **kwargs),
            'val': cls([v for k, v in data_dict.items() 
                        if id_split_dict[k] == 1], **kwargs),
            'test': cls([v for k, v in data_dict.items() 
                         if id_split_dict[k] == 2], **kwargs),
        }

    def get_features_dimentionality(self):
        """Return source feature widths in configured ``load_feats`` order."""
        item = self.__getitem__(0)

        return [item[feat + '_source'].shape[-1] for feat in self.load_feats
                if feat in self._feat_get_methods.keys()]

    def normalize_feats(self, feats, feats_name):
        """Normalize one feature tensor with its loaded statistics.

        Args:
            feats: Floating tensor ``[T,D]`` on any device.
            feats_name: Statistics key matching the feature's final dimension.

        Returns:
            Standardized values for ``norm_type="std"`` or min/max-scaled values
            for ``norm_type="norm"``. Both branches use epsilon ``1e-5``.
        """
        if feats_name not in self.stats.keys():
            log.error(f"Tried to normalise {feats_name} but did not found stats \
                      for this feature. Try running calculate_statistics.py again.")
        if self.norm_type == "std":
            mean, std = self.stats[feats_name]['mean'].to(feats.device), self.stats[feats_name]['std'].to(feats.device)
            return (feats - mean) / (std + 1e-5)
        elif self.norm_type == "norm":
            max, min = self.stats[feats_name]['max'].to(feats.device), self.stats[feats_name]['min'].to(feats.device)
            
            if (feats - min) / (max - min + 1e-5) >= 1.05 and (feats - min) / (max - min + 1e-5) <= -0.01:
                print("asdasdasdasd")
            return (feats - min) / (max - min + 1e-5)

    def _get_body_joints(self, data):
        joints = to_tensor(data['joint_positions'][:, :self.n_body_joints, :])
        return rearrange(joints, '... joints dims -> ... (joints dims)')

    def _get_joint_global_orientations(self, data):
        body_pose = to_tensor(data['rots'][..., 3:3 + 3*21])  # drop pelvis orientation
        body_orient = to_tensor(data['rots'][..., :3])
        joint_glob_oris = local_to_global_orient(body_orient, body_pose,
                                                 self.body_chain,
                                                 input_format='aa',
                                                 output_format="rotmat")
        return rearrange(joint_glob_oris, '... j k d -> ... (j k d)')

    def _get_joint_angular_velocity(self, data):
        pose = to_tensor(data['rots'][..., 3:3 + 3*21])  # drop pelvis orientation
        # pose = rearrange(pose, '... (j c) -> ... j c', c=3)
        # pose = axis_angle_to_matrix(to_tensor(pose))
        pose = transform_body_pose(pose, "aa->rot")
        rot_diffs = torch.einsum('...ik,...jk->...ij', pose, pose.roll(1, 0))
        rot_diffs[0] = torch.eye(3).to(rot_diffs.device)  # suppose zero angular vel at first frame
        return rearrange(matrix_to_rotation_6d(rot_diffs), '... j c -> ... (j c)')

    def _get_wrists_angular_velocity(self, data):
        pose = to_tensor(data['rots'][..., 3:3 + 3*21])  # drop pelvis orientation
        # pose = rearrange(pose, '... (j c) -> ... j c', c=3)
        # pose = axis_angle_to_matrix(to_tensor(pose[..., 19:21, :]))
        pose = transform_body_pose(pose, "aa->rot")
        rot_diffs = torch.einsum('...ik,...jk->...ij', pose, pose.roll(1, 0))
        rot_diffs[0] = torch.eye(3).to(rot_diffs.device)  # suppose zero angular vel at first frame
        return rearrange(matrix_to_rotation_6d(rot_diffs), '... j c -> ... (j c)')

    def _get_wrists_angular_velocity_euler(self, data):
        pose = to_tensor(data['rots'][..., 3:3 + 3*21])  # drop pelvis orientation
        pose = rearrange(pose, '... (j c) -> ... j c', c=3)
        pose = transform_body_pose(to_tensor(pose[..., 19:21, :]), "aa->rot")
        rot_diffs = torch.einsum('...ik,...jk->...ij', pose, pose.roll(1, 0))
        rot_diffs[0] = torch.eye(3).to(rot_diffs.device)  # suppose zero angular vel at first frame
        return rearrange(matrix_to_euler_angles(rot_diffs, "XYZ"), '... j c -> ... (j c)')

    def _get_body_joints_vel(self, data):
        joints = to_tensor(data['joint_positions'][:, :self.n_body_joints, :])
        joint_vel = joints - joints.roll(1, 0)  # shift one right and subtract
        joint_vel[0] = 0
        return rearrange(joint_vel, '... j c -> ... (j c)')

    def _get_body_joints_local_wo_z_rot(self, data):
        """get body joint coordinates relative to the pelvis"""
        joints = to_tensor(data['joint_positions'][:, :self.n_body_joints, :])
        pelvis_transl = to_tensor(joints[:, 0, :])
        joints_glob = to_tensor(joints[:, :self.n_body_joints, :])
        pelvis_orient = to_tensor(data['rots'][..., :3])

        pelvis_orient_z = get_z_rot(pelvis_orient, in_format="aa")
        # pelvis_orient_z = transform_body_pose(pelvis_orient_z, "aa->rot").float()
        # relative_joints = R.T @ (p_global - pelvis_translation)
        rel_joints = torch.einsum('fdi,fjd->fji',
                                  pelvis_orient_z,
                                  joints_glob - pelvis_transl[:, None, :])
 
        return rearrange(rel_joints, '... j c -> ... (j c)')

    def _get_body_joints_rel(self, data):
        """get body joint coordinates relative to the pelvis"""
        joints = to_tensor(data['joint_positions'][:, :self.n_body_joints, :])
        pelvis_transl = to_tensor(joints[:, 0, :])
        joints_glob = to_tensor(joints[:, :self.n_body_joints, :])
        pelvis_orient = to_tensor(data['rots'][..., :3])
        pelvis_orient = transform_body_pose(pelvis_orient, "aa->rot").float()
        # relative_joints = R.T @ (p_global - pelvis_translation)
        rel_joints = torch.einsum('fdi,fjd->fji', pelvis_orient, joints_glob - pelvis_transl[:, None, :])
        return rearrange(rel_joints, '... j c -> ... (j c)')

    @staticmethod
    def _get_framerate(data):
        """get framerate"""
        return torch.tensor([30])

    @staticmethod
    def _get_chunk_start(data):
        """get number of original sequence frames"""
        return torch.tensor([data['chunk_start']])

    @staticmethod
    def _get_num_frames(data):
        """get number of original sequence frames"""
        return torch.tensor([data['rots'].shape[0]])

    def _get_body_transl(self, data):
        """get body pelvis tranlation"""
        return to_tensor(data['trans'])
        # body.translation is NOT the same as the pelvis translation=
        # return to_tensor(data.body.params.transl)

    def _get_body_transl_z(self, data):
        """get body pelvis tranlation"""
        return to_tensor(data['joint_positions'])[:, 0, 2:] # only z

    def _get_body_transl_delta(self, data):
        """get body pelvis tranlation delta"""
        trans = to_tensor(data['trans'])
        trans_vel = trans - trans.roll(1, 0)  # shift one right and subtract
        trans_vel[0] = 0  # zero out velocity of first frame
        return trans_vel

    def _get_body_transl_delta_pelv(self, data):
        """
        get body pelvis tranlation delta relative to pelvis coord.frame
        v_i = t_i - t_{i-1} relative to R_{i-1}
        """
        trans = to_tensor(data['trans'])
        trans_vel = trans - trans.roll(1, 0)  # shift one right and subtract
        pelvis_orient = transform_body_pose(to_tensor(data['rots'][..., :3]), "aa->rot")
        trans_vel_pelv = change_for(trans_vel, pelvis_orient.roll(1, 0))
        trans_vel_pelv[0] = 0  # zero out velocity of first frame
        return trans_vel_pelv

    def _get_body_transl_delta_pelv_xy(self, data):
        """
        get body pelvis tranlation delta while removing the global z rotation of the pelvis
        v_i = t_i - t_{i-1} relative to R_{i-1}_xy
        """
        trans = to_tensor(data['trans'])
        trans_vel = trans - trans.roll(1, 0)  # shift one right and subtract
        pelvis_orient = to_tensor(data['rots'][..., :3])
        R_z = get_z_rot(pelvis_orient, in_format="aa")
        # rotate -R_z
        trans_vel_pelv = change_for(trans_vel, R_z.roll(1, 0), forward=True)
        trans_vel_pelv[0] = 0  # zero out velocity of first frame
        return trans_vel_pelv

    def _get_body_transl_delta_pelv_xy_wo_z(self, data):
        """
        get body pelvis tranlation delta while removing the global z rotation of the pelvis
        v_i = t_i - t_{i-1} relative to R_{i-1}_xy
        """
        trans = to_tensor(data['joint_positions'][:, 0, :])
        # trans = to_tensor(data['trans'])
        trans_vel = trans - trans.roll(1, 0)  # shift one right and subtract
        pelvis_orient = to_tensor(data['rots'][..., :3])
        R_z = get_z_rot(pelvis_orient, in_format="aa")
        # rotate -R_z
        trans_vel_pelv = change_for(trans_vel, R_z.roll(1, 0), forward=True)
        trans_vel_pelv[0] = 0  # zero out velocity of first frame
        return trans_vel_pelv[..., :2]

    def _get_body_orient(self, data):
        """get body global orientation"""
        # default is axis-angle representation
        pelvis_orient = to_tensor(data['rots'][..., :3])
        if self.rot_repr == "6d":
            # axis-angle to rotation matrix & drop last row
            pelvis_orient = transform_body_pose(pelvis_orient, "aa->6d")
        return pelvis_orient

    def _get_body_orient_xy(self, data):
        """get body global orientation"""
        # default is axis-angle representation
        pelvis_orient = to_tensor(data['rots'][..., :3])
        if self.rot_repr == "6d":
            # axis-angle to rotation matrix & drop last row
            pelvis_orient_xy = remove_z_rot(pelvis_orient, in_format="aa")
        return pelvis_orient_xy

    def _get_body_orient_delta(self, data):
        """get global body orientation delta"""
        # default is axis-angle representation
        pelvis_orient = to_tensor(data['rots'][..., :3])
        pelvis_orient_delta = rot_diff(pelvis_orient, in_format="aa",
                                       out_format=self.rot_repr)
        return pelvis_orient_delta

    def _get_z_orient_delta(self, data):
        """get global body orientation delta"""
        # default is axis-angle representation
        pelvis_orient = to_tensor(data['rots'][..., :3])
        pelvis_orient_z = get_z_rot(pelvis_orient, in_format="aa")
        pelvis_orient_z = transform_body_pose(pelvis_orient_z, "rot->aa")
        z_orient_delta = rot_diff(pelvis_orient_z, in_format="aa",
                                       out_format=self.rot_repr)
        return z_orient_delta

    def _get_body_pose(self, data):
        """get body pose"""
        # default is axis-angle representation: Frames x (Jx3) (J=21)
        pose = to_tensor(data['rots'][..., 3:3 + 21*3])  # drop pelvis orientation
        pose = transform_body_pose(pose, f"aa->{self.rot_repr}")
        return pose

    def _get_body_pose_delta(self, data):
        """get body pose rotational deltas"""
        # default is axis-angle representation: Frames x (Jx3) (J=21)
        pose = to_tensor(data['rots'][..., 3:3 + 21*3])  # drop pelvis orientation
        pose_diffs = rot_diff(pose, in_format="aa", out_format=self.rot_repr)
        return pose_diffs

    def __len__(self):
        return len(self.data)

    @staticmethod
    def _canonica_facefront(rotations, translation):
        rots_motion = rotations
        trans_motion = translation
        datum_len = rotations.shape[0]
        rots_motion_rotmat = transform_body_pose(rots_motion.reshape(datum_len,-1, 3),'aa->rot')
        orient_R_can, trans_can = canonicalize_rotations(rots_motion_rotmat[:, 0],trans_motion)            
        rots_motion_rotmat_can = rots_motion_rotmat
        rots_motion_rotmat_can[:, 0] = orient_R_can
        translation_can = trans_can - trans_can[0]
        rots_motion_aa_can = transform_body_pose(rots_motion_rotmat_can,'rot->aa')
        rots_motion_aa_can = rearrange(rots_motion_aa_can, 'F J d -> F (J d)', d=3)
        return rots_motion_aa_can, translation_can

    def __getitem__(self, idx):
        """Build one paired edit sample in the dictionary collate schema.

        Returns:
            ``DotDict`` containing ``<feature>_source`` and ``<feature>_target``
            tensors ``[T,D_feature]``, ``length_source``, ``length_target``, edit
            ``text``, fixed ``framerate=[30]``, ``dataset_name``, numeric ``split``,
            and sample ``id``.
        """
        datum = self.data[idx]
        data_dict_source = {f'{feat}_source': self._feat_get_methods[feat](datum['motion_source']) for feat in self.load_feats}
        data_dict_target = {f'{feat}_target': self._feat_get_methods[feat](datum['motion_target']) for feat in self.load_feats}
        meta_data_dict = {feat: method(datum) for feat, method in self._meta_data_get_methods.items()}
        data_dict = {**data_dict_source, **data_dict_target, **meta_data_dict}
        data_dict['length_source'] = len(data_dict['body_pose_source'])
        data_dict['length_target'] = len(data_dict['body_pose_target'])

        text_idx = 0
        if self.text_augment_db is not None:
            curtxt = datum['text']
            if self.text_augment_db[curtxt]:
                text_cands = [curtxt] + self.text_augment_db[curtxt]
                if datum['split'] == 0:
                    text_idx = np.random.randint(len(text_cands))
                data_dict['text'] = text_cands[text_idx]
            else:
                data_dict['text'] = datum['text']
        else:
            data_dict['text'] = datum['text']
        data_dict['split'] = datum['split']
        data_dict['id'] = datum['id']
        return DotDict(data_dict)

    def npz2feats(self, idx, npz):
        """Convert one motion-like mapping to raw and available normalized features.

        Args:
            idx: Index used to obtain ``filename`` from ``self.file_list``.
            npz: Mapping providing raw fields consumed by configured feature getters.

        Returns:
            ``DotDict`` with each raw feature, matching ``<feature>_norm`` entries,
            metadata fields, and ``filename``.
        """
        data_dict = {feat: self._feat_get_methods[feat](npz)
                     for feat in self.load_feats}
        if self.stats is not None:
            norm_feats = {f"{feat}_norm": self.normalize_feats(data, feat)
                        for feat, data in data_dict.items()
                        if feat in self.stats.keys()}
            data_dict = {**data_dict, **norm_feats}
        meta_data_dict = {feat: method(npz) for feat, method in self._meta_data_get_methods.items()}
        data_dict = {**data_dict, **meta_data_dict}
        data_dict['filename'] = self.file_list[idx]['filename']
        # data_dict['split'] = self.file_list[idx]['split']
        return DotDict(data_dict)

    def get_all_features(self, idx):
        """Return every configured source/target feature without metadata."""
        datum = self.data[idx]

        data_dict_source = {f'{feat}_source': self._feat_get_methods[feat](datum['motion_source']) for feat in self.load_feats}
        data_dict_target = {f'{feat}_target': self._feat_get_methods[feat](datum['motion_target']) for feat in self.load_feats}
        meta_data_dict = {feat: method(datum) for feat, method in self._meta_data_get_methods.items()}
        # data_dict = {**data_dict_source, **data_dict_target, **meta_data_dict}
        data_dict = {**data_dict_source, **data_dict_target}
        return DotDict(data_dict)


class BASEDataModule(pl.LightningDataModule):
    """MotionFix-specific DataModule base for padded paired-feature dictionaries.

    Args:
        num_workers: Worker count for every loader.
        load_feats: Base feature names passed to ``collate_batch_last_padding``.
        batch_sampler: Non-``None`` enables ``CustomBatchSamplerV4`` for training.
        dataset_percentages: Per-dataset fractional allocations for that sampler.
        train_batch_size: Training batch size when no batch sampler is active.
        val_batch_size: Validation loader batch size.
        test_batch_size: Test loader batch size.
    """

    def __init__(self,
                 num_workers: int,
                 load_feats: List[str],
                 batch_sampler=None,
                 dataset_percentages=None,
                 train_batch_size: int = 64,
                 val_batch_size: int = 32,
                 test_batch_size: int = 32,):
                 # batch_sampler: str | None = None,
                 # dataset_percentages: dict[str, float] | None = None):
        super().__init__()

        collate_fn = lambda b: collate_batch_last_padding(b, load_feats)

        def set_worker_sharing_strategy(worker_id: int) -> None:
            sharing_strategy = "file_system"
            torch.multiprocessing.set_sharing_strategy(sharing_strategy)
        self.dataloader_options = {
            'num_workers': num_workers,
            'collate_fn': collate_fn,
            'drop_last': False,
            'worker_init_fn': set_worker_sharing_strategy,
            'pin_memory': True,
            }
        self.batch_sampler = batch_sampler
        self.ds_perc = dataset_percentages
        self.train_batch_size=train_batch_size
        self.val_batch_size=val_batch_size
        self.test_batch_size=test_batch_size
        # need to be overloaded:
        # - self.Dataset
        # - self._sample_set => load only a small subset
        #   There is an helper below (get_sample_set)
        # - self.nfeats
        # - self.transforms
        self._train_dataset = None
        self._val_dataset = None
        self._test_dataset = None

        # Optional
        self._subset_dataset = None
        
    def get_sample_set(self, overrides={}):
        """Instantiate ``self.Dataset`` from saved hyperparameters and overrides."""
        sample_params = self.hparams.copy()
        sample_params.update(overrides)
        return self.Dataset(**sample_params)

    def train_dataloader(self):
        """Return the shuffled or explicitly mixed training DataLoader."""
        if self.batch_sampler is not None:
            ratio_batch_sampler = CustomBatchSamplerV4(concat_dataset=self.dataset['train'],batch_size=self.train_batch_size,mix_percentages=self.ds_perc)
            del self.dataloader_options['batch_size']
            return DataLoader(self.dataset['train'],batch_sampler=ratio_batch_sampler,**self.dataloader_options)
        else:
            return DataLoader(self.dataset['train'],shuffle=True,**self.dataloader_options)
    def val_dataloader(self):
        """Return the legacy unshuffled validation loader over ``dataset['test']``."""
        self.dataloader_options['batch_size'] = self.val_batch_size
        return DataLoader(self.dataset['test'],shuffle=False,**self.dataloader_options)
    def test_dataloader(self):
        """Return the unshuffled test DataLoader."""
        self.dataloader_options['batch_size'] = self.test_batch_size
        return DataLoader(self.dataset['test'],shuffle=False,**self.dataloader_options)


class MotionFixDataModule(BASEDataModule):
    """Load MotionFix assets, split records, compute stats, and expose loaders.

    Args:
        cfg: Retained configuration object.
        load_feats: Ordered feature names concatenated by downstream models.
        train_batch_size: Training batch size.
        val_batch_size: Validation batch size.
        test_batch_size: Test batch size.
        num_workers: DataLoader worker count.
        datapath: Joblib database path; a sibling ``splits.json`` is required.
        debug: Select ``debug_datapath`` and debug statistics when true.
        debug_datapath: Smaller joblib database for debug mode.
        preproc: Config with ``n_body_joints``, ``stats_file``, and ``norm_type``.
        smplh_path: SMPLH asset path, or normal-mode compatibility value.
        dataset_name: Public dataset name stored on the module.
        rot_repr: Rotation feature representation, conventionally ``"6d"``.
        proportion: Prefix fraction used for train/validation splits; the test split
            is always randomly subsampled to 50% by the retained implementation.
        text_augment: Load paraphrase candidates for training text when true.
        **kwargs: Debug asset overrides, including ``smplh_path_dbg`` when needed.

    Notes:
        Rendering additionally creates SMPLH assets beneath ``./checkpoints`` and
        loads motion statistics from ``./datasets/motionfix`` relative to the caller.
    """


    def __init__(self,
                 cfg,
                 load_feats: List[str],
                 train_batch_size: int = 64,
                 val_batch_size: int = 32,
                 test_batch_size: int = 32,
                 num_workers: int = 16,
                 datapath: str = "",
                 debug: bool = False,
                 debug_datapath: str = "",
                 preproc: DictConfig = None,
                 smplh_path: str = "",
                 dataset_name: str = "",
                 rot_repr: str = "6d",
                 proportion: float = 1.0,
                 text_augment: bool = False,
                 **kwargs):
        super().__init__(train_batch_size=train_batch_size,
                         val_batch_size=val_batch_size,
                         test_batch_size=test_batch_size,
                         num_workers=num_workers,
                         load_feats=load_feats)
        self.name = dataset_name
        self.train_batch_size=train_batch_size
        self.val_batch_size=val_batch_size
        self.test_batch_size=test_batch_size
        self.is_mm = False

        self.datapath = datapath
        self.debug_datapath = debug_datapath

        self.load_feats = load_feats
        self.debug = debug
        self.dataset = {}
        self.preproc = preproc
        self.smpl_p = smplh_path if not debug else kwargs['smplh_path_dbg']
        self.rot_repr = rot_repr
        self.Dataset = MotionFixDataset
        self.norm_type = 'std'
        self.SMPLH = smplx.create('./checkpoints/',model_type="smplh",
                                    gender='neutral', ext='npz',
                                    create_transl=True,
                                    create_global_orient=True,
                                    create_body_pose=True,
                                    create_betas=True,
                                    use_pca=False,
                                    joint_mapper=None,
                                    )
        self.mean_motion = torch.tensor(np.load('./datasets/motionfix/mean_motion.npy'))
        self.std_motion = torch.tensor(np.load('./datasets/motionfix/std_motion.npy'))

        if self.debug:
            # takes <2sec to load
            ds_db_path = Path(self.debug_datapath)
            
        else:
            # takes ~4min to load
            ds_db_path = Path(self.datapath)
        if text_augment:
            dpath = extract_data_path(self.datapath)
            text_aug_db = read_json(f'{dpath}/text-augmentations/paraphrases_dict.json')
            log.info(f'...Loaded Text Augmentations')
        else:
            text_aug_db = None

        log.info(f'...Loading data from {ds_db_path}...')
        dataset_dict_raw = joblib.load(ds_db_path)
        log.info(f'Loaded data from {ds_db_path}.')
        data_dict = cast_dict_to_tensors(dataset_dict_raw)
        
        # add id fiels in order to turn the dict into a list without loosing it
        # random.seed(self.preproc.split_seed)

        splits = read_json(f'{os.path.dirname(datapath)}/splits.json')
        id_split_dict = {}
        data_ids = list(data_dict.keys())
        for id_sample in data_ids:
            if id_sample in splits['train']:
                id_split_dict[id_sample] = 0
            elif id_sample in splits['val']:
                id_split_dict[id_sample] = 1
            else:
                id_split_dict[id_sample] = 2

        for k, v in data_dict.items():
            v['id'] = k
            v['split'] = id_split_dict[k]

        self.stats = self.calculate_feature_stats(MotionFixDataset([v for k,
                                                                  v in data_dict.items()
                                                       if id_split_dict[k] <= 1],
                                                      self.preproc.n_body_joints,
                                                      self.preproc.stats_file,
                                                      self.preproc.norm_type,
                                                      self.smpl_p,
                                                      self.rot_repr,
                                                      self.load_feats,
                                                      ))
        self.stats = cast_dict_to_tensors(self.stats)
        # setup collate function meta parameters
        # self.collate_fn = lambda b: collapPte_batch(b, self.cfg.load_feats)
        # create datasets
        slice_train = int(proportion * len(splits['train']))
        slice_val = int(proportion * len(splits['val']))
        slice_test = int(0.5 * len(splits['test']))

        # log.info(f'Using {100*round(slice_train/len(splits['train']),
        #          2)}% of the data.')
        # log.info(f'Using {slice_train}/{len(splits['train'])} of the data.')

        self.dataset['train'], self.dataset['val'], self.dataset['test'] = (
           MotionFixDataset([v for k, v in data_dict.items()
                           if id_split_dict[k] == 0][:slice_train],
                        self.preproc.n_body_joints,
                        self.preproc.stats_file,
                        self.preproc.norm_type,
                        self.smpl_p,
                        self.rot_repr,
                        self.load_feats,
                        text_aug_db), 
           MotionFixDataset([v for k, v in data_dict.items() 
                           if id_split_dict[k] == 1][:slice_val],
                        self.preproc.n_body_joints,
                        self.preproc.stats_file,
                        self.preproc.norm_type,
                        self.smpl_p,
                        self.rot_repr,
                        self.load_feats,
                        ), 
           MotionFixDataset(random.sample([v for k, v in data_dict.items() 
                               if id_split_dict[k] == 2], 
                              k=slice_test),
                        self.preproc.n_body_joints,
                        self.preproc.stats_file,
                        self.preproc.norm_type,
                        self.smpl_p,
                        self.rot_repr,
                        self.load_feats) 
        )
        for splt in ['train', 'val', 'test']:
            log.info("Set up {} set with {} items.".format(splt, len(self.dataset[splt])))
        self.nfeats = self.dataset['train'].nfeats

    def _canonica_facefront(self, rotations, translation):
        rots_motion = rotations
        trans_motion = translation
        datum_len = rotations.shape[0]
        rots_motion_rotmat = transform_body_pose(rots_motion.reshape(datum_len, -1, 3),'aa->rot')
        orient_R_can, trans_can = canonicalize_rotations(rots_motion_rotmat[:,0],trans_motion)            
        rots_motion_rotmat_can = rots_motion_rotmat
        rots_motion_rotmat_can[:, 0] = orient_R_can
        translation_can = trans_can - trans_can[0]
        rots_motion_aa_can = transform_body_pose(rots_motion_rotmat_can, 'rot->aa')
        rots_motion_aa_can = rearrange(rots_motion_aa_can, 'F J d -> F (J d)', d=3)
        return rots_motion_aa_can, translation_can

    def calculate_feature_stats(self, dataset: MotionFixDataset):
        """Load or compute per-feature statistics over source and target frames.

        Args:
            dataset: Nonempty MotionFix dataset used to enumerate configured features.

        Returns:
            Mapping from base feature name to NumPy ``max/min/mean/std`` arrays of
            shape ``[D_feature]``. If absent, the mapping is saved via ``np.save`` to
            ``preproc.stats_file`` (or its ``_debug`` variant) before reloading.
        """
        stat_path = self.preproc.stats_file
        if self.debug:
            stat_path = stat_path.replace('.npy', '_debug.npy')

        if not exists(stat_path):
            log.info(f"No dataset stats found. Calculating and saving to {stat_path}")
            
            feature_names = dataset.get_all_features(0).keys()
            feature_dict = {name.replace('_source', ''): [] for name in feature_names
                            if '_target' not in name}
            for i in tqdm(range(len(dataset))):
                x = dataset.get_all_features(i)
                for name in feature_names:
                    x_new = x[name]
                    name = name.replace('_source', '')
                    name = name.replace('_target', '')
                    if torch.is_tensor(x_new):
                        feature_dict[name].append(x_new)
            feature_dict = {name: torch.cat(feature_dict[name],dim=0).float() for name in feature_dict.keys()}
            stats = {name: {'max': x.max(0)[0].numpy(),
                            'min': x.min(0)[0].numpy(),
                            'mean': x.mean(0).numpy(),
                            'std': x.std(0).numpy()}
                     for name, x in feature_dict.items()}
            
            # stats_source = {f'{name}_source': v for name, v in stats.items()}
            # stats_target = {f'{name}_target': v for name, v in stats.items()}
            # stats_dup = stats_source | stats_target
            log.info("Calculated statistics for the following features:")
            log.info(feature_names)
            log.info(f"saving to {stat_path}")
            np.save(stat_path, stats)
        log.info(f"Will be loading feature stats from {stat_path}")
        stats = np.load(stat_path, allow_pickle=True)[()]
        return stats
    
    def cat_inputs(self, x_list: List[Tensor]):
        """Concatenate tensors on the feature axis and return their original widths."""
        return torch.cat(x_list, dim=-1), [x.shape[-1] for x in x_list]

    def uncat_inputs(self, x: Tensor, lengths: List[int]):
        """Split a unified feature tensor into final-axis widths from ``lengths``."""
        result = torch.split(x, lengths, dim=-1)
        return result

    def unnorm(self, x, stats):
        """Invert the retained feature normalization using one statistics mapping."""
        if self.norm_type == "standardize" or "std":
            mean = stats['mean'].to(x.device)
            std = stats['std'].to(x.device)
            return x * 2 * (std + 1e-5) + mean
        elif self.norm_type == "min_max":
            max = stats['max'].to(x.device)
            min = stats['min'].to(x.device)
            return x * (max - min + 1e-5) + min
    
    def unnorm_inputs(self, x_list: List[Tensor], names: List[str]):
        """Unnormalize aligned feature tensors using ``self.stats`` by name."""
        x_unnorm = []
        for x, name in zip(x_list, names):
            x_unnorm.append(self.unnorm(x, self.stats[name]))
        return x_unnorm
    
    def norm(self, x, stats):
        """Apply the retained feature normalization using one statistics mapping."""
        if self.norm_type == "standardize" or "std":
            mean = stats['mean'].to(x.device)
            std = stats['std'].to(x.device)
            return (x - mean) / (2*(std + 1e-5))
        elif self.norm_type == "min_max":
            max = stats['max'].to(x.device)
            min = stats['min'].to(x.device)
            assert ((x - min) / (max - min + 1e-5)).min() >= 0
            assert ((x - min) / (max - min + 1e-5)).max() <= 1
            return (x - min) / (max - min + 1e-5)
        
    def norm_inputs(self, x_list: List[Tensor], names: List[str]):
        """Normalize aligned feature tensors using ``self.stats`` by name."""
        x_norm = []
        for x, name in zip(x_list, names):
            x_norm.append(self.norm(x, self.stats[name]))
        
        return x_norm

    def feat2joint(self, feat, unnormalize=True):
        """Reconstruct root translation and 22 rot6d joints from model features.

        Args:
            feat: Floating tensor ``[B,T,D]`` whose concatenated feature order and
                widths match ``load_feats``/``nfeats``. The delta reconstruction
                branch assumes root-translation delta at ``0:3``, XY orientation at
                ``3:9``, Z-orientation delta at ``9:15``, then 21 joint rot6d values.
            unnormalize: Apply feature-wise inverse statistics before reconstruction.

        Returns:
            Tensor ``[B,T,135]`` containing root translation ``0:3`` followed by
            22 joint rot6d values when a supported feature combination is present.
        """
        if feat.shape[1] == 1:
            if unnormalize:
                rots_unnorm = self.cat_inputs(self.unnorm_inputs(self.uncat_inputs(feat,self.nfeats),self.load_feats))[0]
            else:
                rots_unnorm = feat
            full_motion_unnorm = rots_unnorm

        else:
            # - "body_transl_delta_pelv_xy_wo_z" 0-1
            # - "body_transl_z" 2
            # - "body_orient_xy" 3-8
            # - "z_orient_delta" 9-14
            # - "body_pose"
            # - "body_joints_local_wo_z_rot"
            first_trans = torch.zeros(*feat.shape[:-1], 3, device=feat.device)[:, [0]]
            # feats_unnorm = feat
            if unnormalize:
                feats_unnorm = self.cat_inputs(self.unnorm_inputs(self.uncat_inputs(feat,self.nfeats),self.load_feats))[0]
            else:
                feats_unnorm = feat

            # FIRST POSE FOR GENERATION & DELTAS FOR INTEGRATION
            if "body_joints_local_wo_z_rot" in self.load_feats: ## yes
                idx = self.load_feats.index("body_joints_local_wo_z_rot")
                feats_unnorm = feats_unnorm[..., :-self.nfeats[idx]]

            if 'z_orient_delta' in self.load_feats: ## yes
                first_orient_z = torch.eye(3, device=feat.device).unsqueeze(0)  # Now the shape is (1, 1, 3, 3)
                first_orient_z = first_orient_z.repeat(feats_unnorm.shape[0], 1, 1)  # Now the shape is (B, 1, 3, 3)
                first_orient_z = transform_body_pose(first_orient_z, 'rot->6d') 

                # --> first_orient_z convert to 6d
                # integrate z orient delta --> z component tof orientation
                z_orient_delta = feats_unnorm[..., 9:15]

                prev_z = first_orient_z 
                full_z_angle = [first_orient_z[:, None]]
                for i in range(1, z_orient_delta.shape[1]):
                    curr_z = apply_rot_delta(prev_z, z_orient_delta[:, i])
                    prev_z = curr_z.clone()
                    full_z_angle.append(curr_z[:,None])
                full_z_angle = torch.cat(full_z_angle, dim=1)
                full_z_angle_rotmat = get_z_rot(full_z_angle)
                # full_orient = torch.cat([full_z_angle, xy_orient], dim=-1)
                xy_orient = feats_unnorm[..., 3:9]
                xy_orient_rotmat = transform_body_pose(xy_orient, '6d->rot')
                # xy_orient = remove_z_rot(xy_orient, in_format="6d")

                # GLOBAL ORIENTATION
                # full_z_angle = transform_body_pose(full_z_angle_rotmat,
                #                                    'rot->6d')

                # full_global_orient = apply_rot_delta(full_z_angle,
                #                                      xy_orient)
                full_global_orient_rotmat = full_z_angle_rotmat @ xy_orient_rotmat
                full_global_orient = transform_body_pose(full_global_orient_rotmat,'rot->6d')

                first_trans = self.cat_inputs(self.unnorm_inputs([first_trans],['body_transl']))[0]

                # apply deltas
                # get velocity in global c.f. and add it to the state position
                assert 'body_transl_delta_pelv' in self.load_feats
                pelvis_delta = feats_unnorm[..., :3]
                trans_vel_pelv = change_for(pelvis_delta[:, 1:],full_global_orient_rotmat[:, :-1],forward=False)

                # new_state_pos = prev_trans_norm.squeeze() + trans_vel_pelv
                full_trans = torch.cumsum(trans_vel_pelv, dim=1) + first_trans
                full_trans = torch.cat([first_trans, full_trans], dim=1)

                #  "body_transl_delta_pelv_xy_wo_z"
                # first_trans = self.cat_inputs(self.unnorm_inputs(
                #                                         [first_trans],
                #                                         ['body_transl'])
                #                                 )[0]

                # pelvis_xy = pelvis_delta_xy
                # FULL TRANSLATION
                # full_trans = torch.cat([pelvis_xy, 
                #                         feats_unnorm[..., 2:3][:,1:]], dim=-1)  
                #############
                full_rots = torch.cat([full_global_orient, feats_unnorm[...,15:15+21*6]],dim=-1)
                full_motion_unnorm = torch.cat([full_trans, full_rots], dim=-1)

            elif "body_transl" in self.load_feats and "body_orient" in self.load_feats and "body_pose" in self.load_feats:
                full_motion_unnorm = feats_unnorm[...,:135]


        return full_motion_unnorm # trans=joint[...,:3]), rots=joint[..., 3:3+6*(22)], 

    def feat2motion(self, feat, unnormalize=True, pack_to_dict=True, slice_til=None):
        """Decode model features to SMPLH joint positions.

        Args:
            feat: Floating tensor ``[B,T,D]`` accepted by :meth:`feat2joint`.
            unnormalize: Whether to invert feature statistics first.
            pack_to_dict: Compatibility argument retained but unused.
            slice_til: Compatibility argument retained but unused.

        Returns:
            Tensor ``[B,T,22,3]`` of SMPLH joint positions on ``feat.device``.
        """
        joint = self.feat2joint(feat, unnormalize)
        batchsize, seq_len = joint.shape[0], joint.shape[1]

        # torch_param = {}
        # torch_param['betas'] = torch.zeros([batchsize*seq_len, self.SMPLH.num_betas], dtype=torch.float32, device='cpu')
        # torch_param['transl'] = joint[...,:3].detach().cpu().reshape(batchsize*seq_len, -1)
        # torch_param['global_orient'] = transform_body_pose(joint[..., 3:3+6],"6d->aa").detach().cpu().reshape(batchsize*seq_len, -1)
        # torch_param['body_pose'] =  transform_body_pose(joint[..., 3+6:3+6*(22)],"6d->aa").detach().cpu().reshape(batchsize*seq_len, -1)
        # torch_param['left_hand_pose'] = torch.zeros([batchsize*seq_len, 45], dtype=torch.float32, device='cpu')
        # torch_param['right_hand_pose'] = torch.zeros([batchsize*seq_len, 45], dtype=torch.float32, device='cpu')
        self.SMPLH = self.SMPLH.to(joint.device)
        torch_param = {}
        torch_param['betas'] = torch.zeros([batchsize*seq_len, self.SMPLH.num_betas], dtype=torch.float32, device=joint.device)
        torch_param['transl'] = joint[...,:3].reshape(batchsize*seq_len, -1)
        torch_param['global_orient'] = transform_body_pose(joint[..., 3:3+6],"6d->aa").reshape(batchsize*seq_len, -1)
        torch_param['body_pose'] =  transform_body_pose(joint[..., 3+6:3+6*(22)],"6d->aa").reshape(batchsize*seq_len, -1)
        torch_param['left_hand_pose'] = torch.zeros([batchsize*seq_len, 45], dtype=torch.float32, device=feat.device)
        torch_param['right_hand_pose'] = torch.zeros([batchsize*seq_len, 45], dtype=torch.float32,  device=feat.device)
        output = self.SMPLH(return_verts=True, **torch_param)
        motion = output.joints.reshape(batchsize, seq_len, -1, 3)[:,:,:22,:]

        return motion
