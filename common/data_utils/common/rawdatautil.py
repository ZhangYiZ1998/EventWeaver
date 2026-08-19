from common.datautil import *
from scipy.spatial.transform import Rotation as R, Slerp
from os.path import join as pjoin
import os


def _env_or(default: str, env_name: str) -> str:
    value = str(os.environ.get(env_name, "") or "").strip()
    return value if value else default


human3d_path = {}
human3d_path['root'] = './HumanML3D'
human3d_path['motion'] = './HumanML3D/joints'
human3d_path['text'] = './HumanML3D/texts'
human3d_path['split'] = './HumanML3D/split'
human3d_path['mean'] = _env_or('./HumanML3D/mean_new.npy', 'NEWPROJ_HUMAN3D_MEAN_PATH')
human3d_path['std'] = _env_or('./HumanML3D/std_new.npy', 'NEWPROJ_HUMAN3D_STD_PATH')
human3d_path['12d'] = _env_or('./HumanML3D/single_motionnew', 'NEWPROJ_HUMAN3D_MOTION12D_PATH')
human3d_path['traj'] = './HumanML3D/traj'

interhuman_path = {}
interhuman_path['root'] = './interhuman'
interhuman_path['motion'] = './interhuman/motions'
interhuman_path['text'] = './interhuman/annots'
interhuman_path['hand'] = './interhuman/motions_processed'
interhuman_path['split'] = './interhuman/split'
interhuman_path['mean'] = './interhuman/mean.npy'
interhuman_path['std'] = './interhuman/std.npy'
interhuman_path['12d'] = './interhuman_12d'
interhuman_path['traj'] = './interhuman/traj'

interx_path = {}
interx_path['root'] = './interx'
interx_path['motion'] = './interx/motions'
interx_path['text'] = './interx/processed/texts_processed'
interx_path['split'] = './interx/splits'

interx_path['mean'] = './interx/mean.npy'
interx_path['std'] = './interx/std.npy'
interx_path['12d'] = './interx_12d'
interx_path['traj'] = './interx/traj'

def slerp_pose_sequence(pose1, pose2, n_frames):
    pose1_rot = R.from_rotvec(pose1.reshape(-1, 3))
    pose2_rot = R.from_rotvec(pose2.reshape(-1, 3))
    alphas = np.linspace(0, 1, n_frames)
    J = pose1_rot.as_rotvec().shape[0]
    slerped_all = []

    for j in range(J):
        key_rots = R.from_rotvec([pose1_rot[j].as_rotvec(), pose2_rot[j].as_rotvec()])
        slerp = Slerp([0, 1], key_rots)
        rots_interp = slerp(alphas).as_rotvec()  # (n_frames, 3)
        slerped_all.append(rots_interp)

    return np.concatenate(slerped_all, axis=1)  # (n_frames, J*3)



def smooth_transition_optimization(pose_transition, n_iters=100, lr=1e-2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    poses = torch.tensor(pose_transition, dtype=torch.float32, requires_grad=True, device=device)
    optimizer = torch.optim.Adam([poses], lr=lr)
    for _ in range(n_iters):
        optimizer.zero_grad()
        velocity = poses[1:] - poses[:-1]
        acceleration = velocity[1:] - velocity[:-1]
        vel_loss = (velocity**2).mean()
        acc_loss = (acceleration**2).mean()
        loss = vel_loss + 0.1 * acc_loss
        loss.backward()
        optimizer.step()
    return poses.detach().cpu().numpy()


def normal_interpo(A,B,n):
    diff = B[0] - A[-1]
    ls = []
    for i, move in enumerate(A[-n:]):
        move = move + diff * (i+1)/n
        ls.append(move)
    return np.array(ls)

def insert_transition_segment(poses_A, poses_B, trans_A, trans_B,rootori_A,rootori_B, n_transition=30, optimize=True):

    if n_transition >= len(poses_A):
        n_transition = len(poses_A) - 1
    pose_transition=normal_interpo(poses_A ,poses_B ,n_transition)
    poses_new = np.concatenate([
        poses_A[:-n_transition],
        pose_transition,
        poses_B[1:]
    ], axis=0)


    trans_new = np.concatenate([
        trans_A,
        trans_B[1:]
        ], axis=0)

    rootori_new = np.concatenate([
        rootori_A,
        rootori_B[1:]
        ], axis=0)

    return poses_new, trans_new,rootori_new



def transition_pipeline(
    body_pose_A, body_pose_B,
    trans_A, trans_B,
    root_orient_A, root_orient_B,
    n_transition=20, optimize=True, mode='A_to_B'):

    def compute_alignment(R_src, t_src, R_tgt, t_tgt):
        R_src_mat = R.from_rotvec(R_src).as_matrix()
        R_tgt_mat = R.from_rotvec(R_tgt).as_matrix()

        R_align = R_tgt_mat @ R_src_mat.T
        t_align = t_tgt - (R_align @ t_src)
        return R_align, t_align

    if mode == 'A_to_B':
        R_align, t_align = compute_alignment(
            root_orient_A[-1], trans_A[-1],
            root_orient_B[0], trans_B[0]
        )

        trans_A_aligned = (R_align @ trans_A.T).T + t_align
        root_A_rot = R.from_rotvec(root_orient_A).as_matrix()
        root_orient_A_aligned = R.from_matrix((R_align @ root_A_rot)).as_rotvec()

        A_pose, B_pose = body_pose_A, body_pose_B
        A_root, B_root = root_orient_A_aligned, root_orient_B
        A_trans, B_trans = trans_A_aligned, trans_B

    elif mode == 'B_to_A':
        R_align, t_align = compute_alignment(
            root_orient_B[0], trans_B[0],
            root_orient_A[-1], trans_A[-1]
        )

        trans_B_aligned = (R_align @ trans_B.T).T + t_align
        root_B_rot = R.from_rotvec(root_orient_B).as_matrix()
        root_orient_B_aligned = R.from_matrix((R_align @ root_B_rot)).as_rotvec()

        A_pose, B_pose = body_pose_A, body_pose_B
        A_root, B_root = root_orient_A, root_orient_B_aligned
        A_trans, B_trans = trans_A, trans_B_aligned

    else:
        raise ValueError("mode must be either 'A_to_B' or 'B_to_A'")
    
    poses_full, trans_full ,root_orient_full= insert_transition_segment(
        A_pose, B_pose,
        A_trans, B_trans,
        A_root, B_root,
        n_transition=n_transition, optimize=optimize
    )

    return poses_full, trans_full, root_orient_full


def align_sequence_to_xz_ground(motion):
    trans, root_orient = motion['trans'], motion['root_orient']
    R_current = R.from_rotvec(root_orient[0]).as_matrix()
    xznorm = np.linalg.norm( [R_current[0,2], R_current[2,2]])
    target_z = np.array([0, R_current[1,2],xznorm])
    target_x = np.array([1, 0, 0])
    target_y = np.cross(target_z, target_x)
    if target_y[1] < 0:  
        target_y *= -1
        target_z *= -1
    R_target = np.stack([target_x, target_y, target_z], axis=1)
    R_align = R_target @ R_current.T 
    trans_aligned = (R_align @ trans.T).T
    trans_aligned[:,[0,2]] -= trans_aligned[0,[0,2]]    
    R_root_all = R.from_rotvec(root_orient).as_matrix()
    R_root_aligned = np.einsum('ij,tjk->tik', R_align, R_root_all)
    root_orient_aligned = R.from_matrix(R_root_aligned).as_rotvec()
    align_motion = motion.copy()
    align_motion['trans'], align_motion['root_orient'] = trans_aligned, root_orient_aligned
    return align_motion





def split_hand(motion ,hand = False):
    if hand:
        motion['pose_lhand'] = motion['pose_body'][:, 21:36].reshape(-1,45)
        motion['pose_rhand'] = motion['pose_body'][:, 36:51].reshape(-1,45)
    else:
        motion['pose_lhand'] = None
        motion['pose_rhand'] = None
    motion['pose_body'] = motion['pose_body'][:, :21].reshape(-1,63)
    return motion



def rotation(trans,root_orient):

    Rx = R.from_euler('x', -90, degrees=True).as_matrix()
    trans_new = (Rx @ trans.T).T  # (T, 3)
    # Apply the same frame rotation to the root orientation.
    rot = R.from_rotvec(root_orient)          # Source shape: (T, 3).
    rotmat = rot.as_matrix()                  # Matrix shape: (T, 3, 3).
    rotmat_new = Rx @ rotmat                  # Left-multiply every frame.
    root_orient_new = R.from_matrix(rotmat_new).as_rotvec()  # Restore (T, 3).
    return trans_new, root_orient_new


#in:motion1 ,motion2 ,framenum to interpolate ,mode =  'A_to_B' Bfix,'B_to_A' Afix  
#out: motion1+motion2
def conc_two(p1 , p2 ,interplo= 30,mode = 'A_to_B'):
    motion1 = p1.copy()
    motion2 = p2.copy()
    assert motion1['pose_body'].shape[1] == motion2['pose_body'].shape[1]
    new = {}
    root_orientA = motion1['root_orient']
    root_orientB = motion2['root_orient']
    
    A_pose_3D = motion1['pose_body']
    B_pose_3D = motion2['pose_body']
    A_trans = motion1['trans']
    B_trans = motion2['trans']

    poses_full, trans_full, root_orient_full = transition_pipeline(A_pose_3D,B_pose_3D,A_trans,B_trans,root_orientA,root_orientB,n_transition= interplo,mode=mode)
    
    new['pose_body'] = poses_full
    new['trans'] = trans_full
    new['root_orient'] = root_orient_full
    new['mocap_framerate'] = 30
    new['selftext'] = motion1.get('selftext', motion1.get('context')) + ' then ' + motion2.get('selftext', motion1.get('context'))
    new['cotext'] = new['selftext']
    new['name'] = motion1['name'] + '_' + motion2['name'] 
    return new



def mirror_smplx_sequence(motion):

    data = motion.copy()  

    trans = data['trans']            # (T, 3)
    root_orient = data['root_orient']  # (T, 3)
    pose_body = data['pose_body']    # (T, 63) = 21 joints * 3

    left_hand_pose = data.get('left_hand_pose', None)  # (T, 45)
    right_hand_pose = data.get('right_hand_pose', None)  # (T, 45)
    jaw_pose = data.get('jaw_pose', None)
    leye_pose = data.get('leye_pose', None)
    reye_pose = data.get('reye_pose', None)

    trans_mirrored = trans.copy()
    trans_mirrored[:, 0] *= -1  

    root_rotmat = R.from_rotvec(root_orient).as_matrix()  # (T, 3, 3)

    M = np.diag([-1, 1, 1])
    root_mirrored = M @ root_rotmat @ M
    root_orient_mirrored = R.from_matrix(root_mirrored).as_rotvec()


    body_pose_rotmat = R.from_rotvec(pose_body.reshape(-1, 3)).as_matrix().reshape(-1, 21, 3, 3)
    body_pose_mirrored = M @ body_pose_rotmat @ M
    pose_body_mirrored = R.from_matrix(body_pose_mirrored.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 21, 3)

    mirror_index_map = [
        1, 0,
        2, 4, 3,
        5, 7, 6,
        8, 10, 9,
        11,
        13, 12,
        14,
        16, 15,
        18, 17,
        20, 19,
    ]
    pose_body_mirrored = pose_body_mirrored[:, mirror_index_map].reshape(-1, 63)


    def mirror_pose(pose):
        if pose is None: return None
        mat = R.from_rotvec(pose.reshape(-1, 3)).as_matrix()
        mat_mirror = M @ mat @ M
        return R.from_matrix(mat_mirror).as_rotvec().reshape(pose.shape)

    left_hand_mirrored = mirror_pose(right_hand_pose) if right_hand_pose is not None else None
    right_hand_mirrored = mirror_pose(left_hand_pose) if left_hand_pose is not None else None   #TODO
    # Package mirrored fields without changing the source mapping.
    save_dict = {
        'trans': trans_mirrored,
        'root_orient': root_orient_mirrored,
        'pose_body': pose_body_mirrored.reshape(-1, 21, 3), 
        'mocap_framerate': data.get('mocap_framerate', 30)  
    }
    if left_hand_mirrored is not None:
        save_dict['left_hand_pose'] = left_hand_mirrored
    if right_hand_mirrored is not None:
        save_dict['right_hand_pose'] = right_hand_mirrored
    if jaw_pose is not None:
        save_dict['jaw_pose'] = jaw_pose
    if leye_pose is not None:
        save_dict['leye_pose'] = leye_pose
    if reye_pose is not None:
        save_dict['reye_pose'] = reye_pose

    return save_dict



def mirror(motion):
    data = copy.deepcopy(motion)  
    data['trans'][:, 0] *= -1           
    data['root_orient'][..., 1] *= -1
    data['root_orient'][..., 2] *= -1

    mirror_index_map = [
        1, 0,
        2, 4, 3,
        5, 7, 6,
        8, 10, 9,
        11,
        13, 12,
        14,
        16, 15,
        18, 17,
        20, 19,
        36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,
        21,22,23,24,25,26,27,28,29,30,31,32,33,34,35
    ]

    data['pose_body'][..., 1] *= -1  
    data['pose_body'][..., 2] *= -1 
    data['pose_body'] = data['pose_body'][:, mirror_index_map]

    return data




def load_text_from_file(file_path):
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            lines = f.readlines()
            for i in range(len(lines)):
                lines[i] = lines[i].split('#')[0].strip()  
            return lines

    else:
        print(f"File {file_path} does not exist.")
        return ['']

#process for raw data
def getnpz(file ,allow_pickle=True, hand = False):
    name = file.split('.')[0] 
    path = pjoin(human3d_path['motion'], name+ '.npz')
    motion = dict(np.load(path, allow_pickle=allow_pickle))
    text_path = pjoin(human3d_path['text'], name + '.txt')
    motion['selftext'] = load_text_from_file(text_path)
    motion['root_orient'] = motion['pose_body'][:,0].reshape(-1,3)
    motion['pose_body'] = motion['pose_body'][:,1:] if hand else motion['pose_body'][:,1:22]
    motion['trans'] = (R_3d @ motion['trans'].T).T
    rall = R.from_rotvec(motion['root_orient']).as_matrix()       # (T, 3, 3)
    R_root_aligned = np.einsum('ij,tjk->tik', R_3d, rall)
    motion['root_orient'] = R.from_matrix(R_root_aligned).as_rotvec()
    motion['mocap_framerate'] = 30
    return motion

def sample(motion, rate):
    motion['pose_body'] = motion['pose_body'][::rate]
    motion['trans'] = motion['trans'][::rate]
    motion['root_orient'] = motion['root_orient'][::rate]
    motion['mocap_framerate'] = 30
    return motion


def getinterx(name, allow_pickle=True, hand = False):

    rate = 4
    path = pjoin(interx_path['motion'], name )
    p1 = dict(np.load(pjoin(path,'P1.npz'),allow_pickle=allow_pickle))
    p2 = dict(np.load(pjoin(path,'P2.npz'),allow_pickle=allow_pickle))
    text_path = pjoin(interx_path['text'], name + '.txt')
    p1['cotext'] = load_text_from_file(text_path)
    p2['cotext'] = p1['cotext'] 
    if hand:
        p1['pose_body'] = np.concatenate([p1['pose_body'],p1['pose_lhand'],p1['pose_rhand']],axis=1)
        p2['pose_body'] = np.concatenate([p2['pose_body'],p2['pose_lhand'],p2['pose_rhand']],axis=1)
    p1 = sample(p1,rate)
    p2 = sample(p2,rate)
    return p1,p2


def getinterhuman(file , allow_pickle=True , hand = False):
    name = file.split('.')[0] 
    path = pjoin(interhuman_path['motion'], name+ '.pkl' )
    data = np.load(path, allow_pickle=allow_pickle)
    motion1 = {}
    motion2 = {}
    rate = 2
    motion1 = data['person1']
    motion2 = data['person2']
    text_path = pjoin(interhuman_path['text'], name + '.txt')
    m1_text_path = pjoin(interhuman_path['p1text'], name + '.txt')
    m2_text_path = pjoin(interhuman_path['p2text'], name + '.txt')
    motion1['cotext'] = load_text_from_file(text_path)
    motion2['cotext'] = motion1['cotext']
    motion1['selftext'] = load_text_from_file(m1_text_path)
    motion2['selftext'] = load_text_from_file(m2_text_path)
    motion1['pose_body'] = motion1['pose_body'].reshape( -1 ,21, 3)
    motion2['pose_body'] = motion2['pose_body'].reshape( -1 ,21, 3)      
    motion1 = sample(motion1,rate)
    motion2 = sample(motion2,rate)
    length = min(motion1['pose_body'].shape[0], motion2['pose_body'].shape[0])
    if hand:
        pass
        hand1_path = pjoin(interhuman_path['hand'], 'person1', name + '.npy')
        hand2_path = pjoin(interhuman_path['hand'], 'person2', name + '.npy')
        hand1 = np.load(hand1_path, allow_pickle=allow_pickle)[:,312:492 ].reshape(-1,30,6)
        hand2 = np.load(hand2_path, allow_pickle=allow_pickle)[:,312:492 ].reshape(-1,30,6)
        hand1 = rot6d2axisnp(hand1)
        hand2 = rot6d2axisnp(hand2) 
        length = min(hand1.shape[0], hand2.shape[0],length)
        motion1['pose_body'] =np.concatenate([motion1['pose_body'][:length],hand1[:length]],axis=1)
        motion2['pose_body'] =np.concatenate([motion2['pose_body'][:length],hand2[:length]],axis=1)
    motion1['pose_body'] = motion1['pose_body'].reshape(motion1['pose_body'].shape[0], -1 , 3)[:length]
    motion2['pose_body'] = motion2['pose_body'].reshape(motion2['pose_body'].shape[0], -1 , 3)[:length]
    motion1['trans'],motion1['root_orient'] =  rotation(motion1['trans'][:length],motion1['root_orient'][:length])
    motion2['trans'],motion2['root_orient'] =  rotation(motion2['trans'][:length],motion2['root_orient'][:length])
    # print(motion1['pose_body'].shape,motion2['pose_body'].shape)
    # print(motion1['trans'].shape,motion2['trans'].shape)
    # print(motion1['root_orient'].shape,motion2['root_orient'].shape)
    return motion1, motion2


def load_motion_to3d(name,hand=False):
    dic = {}
    motion = np.load(pjoin(human3d_path['12d'], name + '.npy'), allow_pickle=True)
    motion = motion if hand else motion[:,:22]
    text = load_text_from_file(pjoin(human3d_path['text'], name + '.txt'))
    pose = motion[:,:,6:12]
    dic['trans'] = motion[:,0,:3]  
    pose3d = rot6d2axisnp(pose)  # convert 6D rotation to axis-angle
    dic['pose_body'] = pose3d[:,1:,:] 
    dic['root_orient'] = pose3d[:,0,:]  # root joint
    dic['selftext'] = text
    dic['mocap_framerate'] = 30
    dic['name'] = name
    return dic

def load_2pmotion_to3d(name,fpv='2',hand=False):
    
    oriname = name[1:] if name.startswith('M') else name
    dataset = 'interx' if oriname.startswith('G') else 'interhuman'
    path = interx_path if dataset == 'interx' else interhuman_path
    dic1 = {}
    dic2 = {}
    motion = np.load(pjoin(path['12d'], name + '.npy'), allow_pickle=True)
    J = 52 if hand else 22
    motion = motion[:,:,:J]
    motion = motion[0] if fpv == '1' else motion[1]  
    motion = [motion[:,:,:12], motion[:,:,12:]] 
    text = load_text_from_file(pjoin(path['text'], name + '.txt'))
    try:
        text1 = load_text_from_file(pjoin(path['p1text'], name + '.txt'))
        text2 = load_text_from_file(pjoin(path['p2text'], name + '.txt'))
    except Exception as e:
        print(f"Error loading text for {name}: {e}")
        text1 = text2 = text
    pose1 = motion[0][:,:,6:]
    pose2 = motion[1][:,:,6:]
    pose3d_1 = rot6d2axisnp(pose1)  # convert 6D rotation to axis
    pose3d_2 = rot6d2axisnp(pose2)
    dic1['pose_body'] = pose3d_1[:,1:,:]
    dic1['root_orient'] = pose3d_1[:,0,:]  # root joint
    dic2['pose_body'] = pose3d_2[:,1:,:]
    dic2['root_orient'] = pose3d_2[:,0,:]  # root joint
    dic1['trans'] = motion[0][:,0,:3]  
    dic2['trans'] = motion[1][:,0,:3]
    dic1['selftext'] = text1
    dic2['selftext'] = text2
    dic1['cotext'] = text
    dic2['cotext'] = text
    dic1['mocap_framerate'] = 30
    dic2['mocap_framerate'] = 30
    dic1['name'] = name + '_p1'
    dic2['name'] = name + '_p2'
    return dic1, dic2


   
