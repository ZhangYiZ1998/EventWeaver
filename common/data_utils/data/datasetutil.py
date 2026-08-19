import h5py
from tqdm import tqdm
import os
from os.path import join as pjoin
import numpy as np
import torch
import cv2
from common.rawdatautil import *
cnnmean =  [146.71793086 ,163.69249179 ,146.32483124 ,70.16866867 ,107.78683622 ,193.56996637]
cnnstd = [81.73220477 ,65.16614147 ,72.37051445 ,42.9346201 ,79.94452544 ,56.73773675]


def _validate_human3d_single_motion(file: np.ndarray) -> None:
    if file.ndim != 3 or file.shape[1] != 52 or file.shape[2] < 12:
        raise ValueError(f"Expected HumanML3D motion shape (T, 52, C>=12), got {file.shape}")


def _apply_human3d_env_overrides(path: dict) -> dict:
    out = dict(path)
    motion12d = str(os.environ.get("NEWPROJ_HUMAN3D_MOTION12D_PATH", "") or "").strip()
    mean_path = str(os.environ.get("NEWPROJ_HUMAN3D_MEAN_PATH", "") or "").strip()
    std_path = str(os.environ.get("NEWPROJ_HUMAN3D_STD_PATH", "") or "").strip()
    if motion12d:
        out["12d"] = motion12d
    if mean_path:
        out["mean"] = mean_path
    if std_path:
        out["std"] = std_path
    return out

class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup, max_iters, verbose=False):
        self.warmup = warmup
        self.max_num_iters = max_iters
        super().__init__(optimizer, verbose=verbose)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 0.5 * (1 + np.cos(np.pi * epoch / self.max_num_iters))
        if epoch <= self.warmup:
            lr_factor *= (epoch+1) * 1.0 / self.warmup
        return lr_factor

def resolve_split_file(split_root, dataset, split):
    split_root = os.fspath(split_root)
    candidates = []
    if dataset == 'human3d' and split in {"train", "val", "test"}:
        candidates.append(os.path.join(split_root, f"{split}_humanml_usable.txt"))
        candidates.append(os.path.join(split_root, f"{split}_humanml.txt"))
    candidates.append(os.path.join(split_root, f"{split}.txt"))

    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Cannot find split file for dataset={dataset!r}, split={split!r} under {split_root}. "
        f"Tried: {candidates}"
    )


def _read_names_union(paths):
    names = []
    seen = set()
    for path in paths:
        with open(path, "r") as f:
            for line in f:
                name = line.strip()
                if not name or name in seen:
                    continue
                seen.add(name)
                names.append(name)
    return names


def read_split_names(split_root, dataset, split):
    split_root = os.fspath(split_root)
    if dataset == 'human3d' and split == 'all':
        usable_paths = [
            os.path.join(split_root, "train_humanml_usable.txt"),
            os.path.join(split_root, "val_humanml_usable.txt"),
            os.path.join(split_root, "test_humanml_usable.txt"),
        ]
        humanml_paths = [
            os.path.join(split_root, "train_humanml.txt"),
            os.path.join(split_root, "val_humanml.txt"),
            os.path.join(split_root, "test_humanml.txt"),
        ]
        if all(os.path.exists(p) for p in usable_paths):
            return _read_names_union(usable_paths), usable_paths
        if all(os.path.exists(p) for p in humanml_paths):
            return _read_names_union(humanml_paths), humanml_paths

    split_file = resolve_split_file(split_root, dataset, split)
    with open(split_file, "r") as f:
        names = [line.strip() for line in f if line.strip()]
    return names, [split_file]


def get_path_datalst(opt,dataset,split):
    if dataset == 'interx':  # Inter-X supplies an additional ignore list.
        path = opt.interx_path
    elif dataset == 'interhuman':
        path = opt.interhuman_path
    elif dataset == 'human3d':
        path = _apply_human3d_env_overrides(opt.human3d_path)
    ignore_list = []
    try:
        ignore_list = open(os.path.join(path['split'], "ignore_list.txt"), "r").read().splitlines()
    except Exception as e:
        print(e)
    data_list, split_files = read_split_names(path['split'], dataset, split)
    print(f"Using split file(s): {split_files}")
    print(len(data_list), 'data in this split')
    return path, data_list,ignore_list

class MotionNormalizer():
    """Apply dataset-specific per-joint z-score normalization.

    Args:
        dataset: Statistics family: ``interx``, ``interhuman``, ``human3d``,
            ``twop``, or ``global``.
        hand: Whether to retain all 52 body-and-hand joints. When false,
            statistics are truncated to the first 22 root/body joints.
        mean_path: Optional explicit ``.npy`` mean path. Must be supplied with
            ``std_path`` and overrides the dataset's configured path.
        std_path: Optional matching standard-deviation path.

    Attributes:
        motion_mean: ``float32`` CPU tensor shaped ``[J, C]``.
        motion_std: Matching standard deviations.

    Notes:
        Current single-person judge/evaluator inputs use ``[T, 22, C]`` or
        ``[B, T, 22, C]`` and broadcast statistics across leading dimensions.
        For the standard 18-channel layout, channels are ``[global position
        xyz, global velocity xyz, rot6d, rot6d velocity]``. HumanML3D also
        accepts its released 16-channel ``single_motionnew`` statistics.
        ``forward`` maps raw features to z-scores and ``backward`` reverses the
        mapping. Both allocate a result, preserve the input device, and do not
        mutate the input.
    """
    def __init__(self,dataset,hand=False, mean_path=None, std_path=None):
        if mean_path is not None or std_path is not None:
            if not mean_path or not std_path:
                raise ValueError("mean_path and std_path must be provided together.")
            pathm = str(mean_path)
            pathst = str(std_path)
        elif dataset == 'interx':
            pathm = interx_path['mean']
            pathst = interx_path['std']
        elif dataset == 'interhuman':
            pathm = interhuman_path['mean']
            pathst = interhuman_path['std']
        elif dataset == 'human3d':
            pathm = human3d_path['mean']
            pathst = human3d_path['std']
        elif dataset == 'twop':
            pathm = 'mean_std/twop_mean.npy'
            pathst = 'mean_std/twop_std.npy'
        elif dataset == 'global':
            pathm = 'mean_std/global_mean.npy'
            pathst = 'mean_std/global_std.npy'
        else:
            raise ValueError(f"Unknown dataset: {dataset}")

        
        mean = np.load(pathm)
        std = np.load(pathst)
        if mean.shape != std.shape:
            raise ValueError(
                f"MotionNormalizer stats shape mismatch for dataset={dataset}: "
                f"mean={mean.shape}, std={std.shape}"
            )
        if dataset == 'human3d':
            if mean.ndim != 2 or mean.shape[0] != 52 or not (mean.shape[1] == 16 or mean.shape[1] >= 18):
                raise ValueError(
                    "HumanML3D mean/std must have shape (52,16) for single_motionnew "
                    "or (52,C>=18) for legacy single_motion. "
                    f"Got {mean.shape} from {pathm}"
                )
        elif dataset in {'interx', 'interhuman'}:
            if mean.ndim != 2 or mean.shape[0] != 52 or mean.shape[1] < 18:
                raise ValueError(
                    f"{dataset} mean/std must have shape (52, C>=18). Got {mean.shape} from {pathm}"
                )
        elif dataset == 'global':
            if mean.ndim != 2 or mean.shape[1] < 18:
                raise ValueError(f"global mean/std must have shape (J, C>=18). Got {mean.shape} from {pathm}")
        if not hand:
            mean = mean[:22]
            std = std[:22]
        self.motion_mean = torch.from_numpy(mean).float()
        self.motion_std = torch.from_numpy(std).float()


    def forward(self, x):
        mean = self.motion_mean.to(x.device)
        std = self.motion_std.to(x.device)
        x = (x - mean) / std
        return x

    def backward(self, x):
        mean = self.motion_mean.to(x.device)
        std = self.motion_std.to(x.device)
        x = x * std + mean
        return x



def get_traj_points(path,color,m=False,downsample=4,pic = 'points'):
    img = cv2.imread(path)
    size = 512//downsample
    if m:
        img = cv2.flip(img, 1)
    img_resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    if color == 'red':
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = cv2.bitwise_or(mask1, mask2)
    elif color == 'green':
        mask = cv2.inRange(hsv, lower_green, upper_green)
    elif color == 'blue':
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
    else:
        raise ValueError("Color must be 'red', 'green' or 'blue'")

    if pic == 'points':
        ys, xs = np.where(mask > 0)
        trajectory_pixels = np.stack([xs, ys], axis=1)/size
        rgbs = img_resized[ys, xs]
        hsvs = hsv[ys, xs]
        features = np.concatenate([rgbs, hsvs], axis=1).astype(np.float32)  # (N,6)
        features_norm = (features - cnnmean) / cnnstd
        data = np.concatenate([trajectory_pixels, features_norm], axis=1)  # (N,8)
        return data
    elif pic == 'picture':
        h, w = img_resized.shape[:2]

        rgb_white = np.zeros((h, w, 3), dtype=np.uint8) 
        hsv_white = np.zeros((h, w, 3), dtype=np.uint8) 
        rgb_masked = rgb_white.copy()
        hsv_masked = hsv_white.copy()
        rgb_masked[mask > 0] = img_resized[mask > 0]
        hsv_masked[mask > 0] = hsv[mask > 0]
        img_6d = np.concatenate([rgb_masked, hsv_masked], axis=2).astype(np.float32)  # (H, W, 6)
        img_6d_norm = (img_6d - cnnmean) / cnnstd 
        return img_6d_norm

def load_2p_data(name,path, hand):
    p1_fpv = {}  #'name' 'text' 'selfmotion' 'othermotion'  ('self_text')
    p2_fpv = {}
    name = name.split('.')[0]
    p1_fpv['name'] = name + '_p1'
    p2_fpv['name'] = name + '_p2'
    dpath = pjoin(path['12d'], name + '.npy')
    tpath = pjoin(path['text'], name[1:] + '.txt') if name.startswith('M') else pjoin(path['text'], name + '.txt')
    text = load_text_from_file(tpath)
 
    data = np.load(dpath, allow_pickle=True) #(2,T,52,36)
    assert data.ndim == 4 and data.shape[2:] == (52, 36), f"Expected shape (2, T, 52, 36), got {data.shape}"
    data = torch.from_numpy(data).float() # (2,T,52,36)
    data = data if hand else data[:,:,:22]#(2,T,22/52,36)

    p1_fpv['text'] = text
    p2_fpv['text'] = text 
    p1_fpv_motion = data[0] # (T,22/52,36)
    p2_fpv_motion = data[1] # (T,22/52,36)
    p1_fpv['p1'] = p1_fpv_motion[...,:18] # (T,J,18)
    p1_fpv['p2'] = p1_fpv_motion[...,18:] # (T,J,18)
    p2_fpv['p2'] = p2_fpv_motion[...,:18] # (T,J,18)
    p2_fpv['p1'] = p2_fpv_motion[...,18:] # (T,J,18)

    return p1_fpv, p2_fpv


def load_1p_data(name,dataset,path,opt,latent_dic=None):
    datals = []
    if dataset in ['interx', 'interhuman']:
        p1_fpv = {}  #'name' 'text' 'selfmotion' 'othermotion'  ('self_text')
        p2_fpv = {}
        name = name.split('.')[0]
        p1_fpv['name'] = name + '_p1'
        p2_fpv['name'] = name + '_p2'
        dpath = pjoin(path['12d'], name + '.npy')        
        if opt.text:
            tpath = pjoin(path['text'], name[1:] + '.txt') if name.startswith('M') else pjoin(path['text'], name + '.txt')
            text = load_text_from_file(tpath)
            p1_fpv['text'] = text
            p2_fpv['text'] = text
        else:
            p1_fpv['text'] = ['']
            p2_fpv['text'] = ['']

        data = np.load(dpath, allow_pickle=True) #(2,T,52,36)
        assert data.ndim == 4 and data.shape[2:] == (52, 36), f"Expected shape (2, T, 52, 36), got {data.shape}"
        data = torch.from_numpy(data).float() # (2,T,52,36)
        data = data if opt.hand else data[:,:,:22]#(2,T,22/52,36)
                        
        p1_fpv_motion = data[0] # (T,22/52,36)           
        p1_fpv['motion'] = p1_fpv_motion[...,:18] # (T,J,18)
        if opt.trajm:
            traj = torch.concatenate([data[0,:,0,[0,2]], data[0,:,0,[18,20]]], dim=0)
            x_min, x_max = traj[:, 0].min(), traj[:, 0].max()
            y_min, y_max = traj[:, 1].min(), traj[:, 1].max()
            size = max(x_max - x_min, y_max - y_min)
            p2_fpv['motion'] = p1_fpv_motion[...,18:] # (T,J,18)                           
            p1_fpv['size'] = size
            p2_fpv['size'] = size
        else:
            p2_fpv_motion = data[1] # (T,22/52,36)
            p2_fpv['motion'] = p2_fpv_motion[...,:18] # (T,J,18)

        datals.append(p1_fpv)
        datals.append(p2_fpv)

    elif dataset == 'human3d':
        data = {}
        name = name.split('.')[0]
        data['name'] = name 
        dpath = pjoin(path['12d'], name + '.npy')
        if opt.text:
            tpath = pjoin(path['text'], name + '.txt')
            data['text'] = load_text_from_file(tpath)
        else:
            data['text'] = ['']

        file = np.load(dpath, allow_pickle=True)
        _validate_human3d_single_motion(file)
        file = torch.from_numpy(file).float()
        file = file if opt.hand else file[:,:22]#(T,22/52,18)
        traj = file[:,0,[0,2]]
        if opt.trajm:
            x_min, x_max = traj[:, 0].min(), traj[:, 0].max()
            y_min, y_max = traj[:, 1].min(), traj[:, 1].max()
            size = max(x_max - x_min, y_max - y_min)
            data['size'] = size
        data['motion'] = file
        if latent_dic is not None:
            data['kwargs'] = get_latent_data(latent_dic)
        datals.append(data)             

    return datals

def get_latent_data(latentdic):
    motion = torch.from_numpy(latentdic['motion_latent'][:])
    pos_abs = torch.from_numpy(latentdic['pos_abs'][:])
    traj = torch.from_numpy(latentdic['traj'][:]).float()
    size = torch.tensor(latentdic['trajsize'][()],dtype=torch.float32)
    group_mask = torch.from_numpy(latentdic['group_mask'][:])
    kwargs = {
                'motion_latent': motion,
                'pos_abs': pos_abs,
                'g_traj': traj,
                'trajsize': size,
                'gpmask': group_mask
            }
    return kwargs

def load_dataset(opt,dataset,mode,datamode='train'):

    path,namelst,ignore_list = get_path_datalst(opt,dataset,datamode)

    print(len(namelst), 'data in this split')
    motionlst = []
    p1_fpv_list = []
    p2_fpv_list = []
    p1mlist = []
    p2mlist = []
    p1lrlst = []
    p2lrlst = []        
    with h5py.File(pjoin(path['root'], 'latent_data.h5'), 'r') as h5file:
        for name in tqdm(namelst):   #normally no need to further process the data, we've processed the data when generating the dataset
            if name in ignore_list :
                continue    
            if torch.rand(()) > opt.datarate:
                continue
            if name not in h5file:
                print(f"Warning: {name} not found in latent_data.h5")
                continue
            try:
                if mode == '1p':
                    data = load_1p_data(name, dataset, path, opt,h5file[name])
                    motionlst.extend(data)
                    if datamode == "train":
                        name = 'M' + name
                        data = load_1p_data(name, dataset, path, opt,h5file[name])
                        motionlst.extend(data)

                elif mode == '2p':  # Laterality-sensitive captions retain both originals and mirrors.
                    p1_fpv, p2_fpv = load_2p_data(name, path, opt.hand)
                    p1m_fpv, p2m_fpv = load_2p_data('M' + name, path, opt.hand)
                    lrflag = False
                    for i in range(len(p1_fpv['text'])):
                        text = p1_fpv['text'][i]
                        if 'left' in text or 'right' in text or 'clockwise' in text or 'counterclockwise' in text:
                            lrflag = True
                            break
                    if lrflag:
                        p1lrlst.append(p1_fpv)
                        p2lrlst.append(p2_fpv)
                        p1lrlst.append(p1m_fpv)
                        p2lrlst.append(p2m_fpv)
                    else:
                        p1_fpv_list.append(p1_fpv)
                        p2_fpv_list.append(p2_fpv)
                        p1mlist.append(p1m_fpv)
                        p2mlist.append(p2m_fpv)

                        
            except Exception as e:
                print(f"Error loading {name}: {e}")
                continue
    return motionlst if mode == '1p' else (p1_fpv_list, p2_fpv_list, p1mlist, p2mlist, p1lrlst, p2lrlst)


def sf_process(motionlst, posevel=False):
    lst = []
    print('Processing motion data for one frame dataset...')
    for move in tqdm(motionlst):
        if posevel:
            d = move['motion'][:-1,:,12:18]
        else:
            d = move['motion'][1:-1,:,6:12]  # (T,J,6)
            d = align_forward(d)
        lst.extend(d)
    return lst



def get_Traj_data(opt,dataset, split='train', downsample=4, pic='points'):
    normer = MotionNormalizer(dataset,opt) if opt.Normalize else None
    p1longlst = []
    p2longlst = []
    path,namelst,ignore_list = get_path_datalst(opt,dataset,split)
    if dataset == 'interx':  # Inter-X supplies precomputed long-motion lists.
        with open(pjoin(path['root'], "p1long_move.txt"), "r") as f:
            p1longlst = f.read().splitlines()
        with open(pjoin(path['root'], "p2long_move.txt"), "r") as f:
            p2longlst = f.read().splitlines()
    elif dataset == 'human3d':
        with open(pjoin(path['root'], "long_move.txt"), "r") as f:
            p1longlst = f.read().splitlines()
            p2longlst = []

    trajlst = []
      
    for name in tqdm(namelst):   
        if name in ignore_list :
            continue
        if name not in p1longlst and name not in p2longlst:
            continue
        if torch.rand(()) > opt.datarate:
            continue
        try:
            imgname = name[1:] if name.startswith('M') else name
            img_path = pjoin(path['traj'], imgname + '.png')
            data = load_1p_data(name, dataset, path, normer=normer, opt=opt)  # (dict) #'name' 'text' 'motion'
            if opt.cache and pic == 'points':
                raise ValueError("Cache is not supported for points visualization.")
            if dataset == 'human3d':
                if not opt.cache:
                    data[0]['trajpoints'] = get_traj_points(img_path,'green',name.startswith('M'), downsample=downsample, pic=pic)   
                else: 
                    data[0]['trajpoints'] = img_path
                    data[0]['color'] = 'green'
            else:
                if name in p2longlst:
                    data[1]['trajpoints'] = get_traj_points(img_path,'red',name.startswith('M'), downsample=downsample, pic=pic)  if not opt.cache else img_path
                    if opt.cache:
                        data[1]['color'] = 'red'
                else: del data[1]
                if name in p1longlst:
                    data[0]['trajpoints'] = get_traj_points(img_path,'blue',name.startswith('M'), downsample=downsample, pic=pic)  if not opt.cache else img_path
                    if opt.cache:
                        data[0]['color'] = 'blue'
                else: del data[0]
                
            for d in data:
                dic = {}                
                traj = d['motion'][:,0,[0,2]]
                size = d['size']
                dists = np.linalg.norm(traj[1:] - traj[:-1], axis=1)
                cumdist = np.concatenate([[0], np.cumsum(dists)])
                percent = cumdist / cumdist[-1] if cumdist[-1] > 0 else cumdist
                traj = traj / size  
                dic['size'] = size
                dic['traj'] = np.concatenate([traj, percent[:, None]], axis=1)  # (T,3)
                dic['trajpoints'] = d['trajpoints']
                dic['text'] = d['text']
                dic['name'] = d['name']
                if opt.cache:
                    dic['color'] = d['color'] 
                trajlst.append(dic)
        except Exception as e:
            print(f"Error loading {name}: {e}")
            continue
    return trajlst

def get_Traj_datav2(opt,dataset, split='train', downsample=4, pic='points'):
    normer = MotionNormalizer(dataset,opt) if opt.Normalize else None
    path,namelst,ignore_list = get_path_datalst(opt,dataset,split)

    print(len(namelst), 'data in this split')

    trajlst = []
    with h5py.File(pjoin(path['root'], 'trajae_latent.h5'), "r") as f:
        for name in tqdm(namelst):   
            if torch.rand(()) > opt.datarate:
                continue
            try:
                size = f[name]['size'][()]
                for v in ['M' , '']: 
                    data = load_1p_data(v+name, dataset, path, opt=opt)  # (dict) #'name' 'text' 'motion'
                    m = 'mirror' if v == 'M' else 'origin'
                    if dataset == 'human3d':
                        data[0]['trajpoints'] = f[name][m][:]
                    else:
                        data[1]['trajpoints'] = f[name][m]['fpv1']['p2']['vec'][:]

                        data[0]['trajpoints'] = f[name][m]['fpv1']['p1']['vec'][:]

                    for d in data:
                        dic = {}
                        traj = d['motion'][:, 0, [0, 2]]
                        dists = np.linalg.norm(traj[1:] - traj[:-1], axis=1)
                        cumdist = np.concatenate([[0], np.cumsum(dists)])
                        percent = cumdist / cumdist[-1] if cumdist[-1] > 0 else cumdist
                        dic['size'] = size
                        dic['traj'] = np.concatenate([traj, percent[:, None]], axis=1)  # (T,3)
                        dic['trajpoints'] = d['trajpoints']
                        dic['text'] = d['text']
                        dic['name'] = d['name']

                        trajlst.append(dic)
            except Exception as e:
                print(f"Error loading {name}: {e}")
                continue
    return trajlst

def cacheget(move, opt, normer=None):
    dic = {}
    name = move['name']
    dic['name'] = name
    dpath = move['motion']
    data = np.load(dpath, allow_pickle=True)  
    if 'p1' in name:
        dic['motion'] = torch.from_numpy(data[0] if opt.hand else data[0][:,:22]).float()
    elif 'p2' in name:
        dic['motion'] = torch.from_numpy(data[1] if opt.hand else data[1][:,:22]).float()
    else:
        dic['motion'] = torch.from_numpy(data if opt.hand else data[:,:22]).float()
    if normer is not None:
        dic['motion'] = normer.forward(dic['motion'])
    if opt.text:
        tpath = move['text']
        try:
            dic['text'] = load_text_from_file(tpath)
            if name.startswith('M'):
                dic['text'] = dic['text'].replace("\n", "").replace("left", "tmp").replace("right", "left").replace("tmp", "right").replace("clockwise", "tmp").replace("counterclockwise","clockwise").replace("tmp","counterclockwise") 
        except FileNotFoundError:
            dic['text'] = ''
    return dic

def get_embedd_data(opt,dataset, split='train'):

    path,namelst,ignore_list = get_path_datalst(opt,dataset,split)

    emblst = []
    with h5py.File(pjoin(path['root'], 'latent_data.h5'), "r") as f:
        for name in tqdm(namelst): 
            if name in ignore_list:
                continue  
            for name in [name, 'M'+name]:    
                if torch.rand(()) > opt.datarate:
                    continue
                try:
                    dic = {}
                    dic['name'] = name
                    dic['pos_abs'] = torch.from_numpy(f[name]['pos_abs'][:])
                    
                    dic['size'] = torch.tensor(f[name]['trajsize'][()],dtype=torch.float32)
                    if dataset == 'human3d':
                        dic['group_mask'] = torch.from_numpy(f[name]['group_mask'][:])  # Currently available for one-person data only.
                        dic['traj'] =  torch.from_numpy(f[name]['traj'][:])
                        dic['motion'] = torch.from_numpy(f[name]['motion_latent'][:])
                        dic['text'] = load_text_from_file(pjoin(path['text'], name + '.txt'))
                        act = f[name]['act'][:]
                        lst= []
                        acts = [x.decode('utf-8') for x in act]
                        for a in acts:
                            l = a.split(' ')
                            lst.append(l)
                        dic['acts'] = lst
                        emblst.append(dic)
                    else:
                        if name.startswith('M'):
                            txt = load_text_from_file(pjoin(path['text'], name[1:] + '.txt'))
                            txt = [t.replace("\n", "").replace("left", "tmp").replace("right", "left").replace("tmp", "right").replace("clockwise", "tmp").replace("counterclockwise","clockwise").replace("tmp","counterclockwise") for t in txt]
                        else:
                            txt = load_text_from_file(pjoin(path['text'], name + '.txt'))
                        dic['text'] = txt
                        dic2 = dic.copy()
                        motion = f[name]['motion_latent'][:]
                        for i,di in enumerate([dic, dic2]):
                            p = i+1
                            di['name'] = name + f'_p{p}'
                            di['motion'] = torch.from_numpy(motion[i,:,:,:64])
                            di['traj'] =  torch.from_numpy(f[name]['traj'][f'fpv{p}'][f'p{p}']['vec'][:])
                            emblst.append(di)

                except Exception as e:
                    print(f"Error loading {name}: {e}")
                    continue
                
    return emblst
