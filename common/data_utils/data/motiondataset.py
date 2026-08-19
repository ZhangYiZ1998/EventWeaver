from torch.utils import data
from data.datasetutil import *
import random

from newproj.data.traindis_utils import gp_to_legacy6, load_traindis_dict, resolve_traindis_path, seg_to_crop_bounds
    
class TwoPersonDataset(data.Dataset):
    """Serve paired Inter-X/InterHuman motions for the legacy evaluator.

    Each item is ``(name, text, person1, person2, length)``. Motion tensors are
    shaped ``[T, J, 18]`` in first-person coordinates with channels ``[global
    position xyz, global velocity xyz, rot6d, rot6d velocity]``; ``J`` is 22 or
    52 according to ``opt.hand``. ``length`` is the unpadded frame count.
    Mirrored samples may be selected randomly, and person order may be swapped.
    When ``opt.Normalize`` is true, both motions are returned as z-scores.
    """
    def __init__(self, opt , split='train'):
        self.opt = opt
        self.normalizer = MotionNormalizer('twop',self.opt.hand) 
        self.normalize = opt.Normalize 
        self.p1data = []
        self.p2data = []
        self.p1mdata = []
        self.p2mdata = []
        self.p1lrlst = []
        self.p2lrlst = []        
        if self.opt.dataset_interx :
            p1_fpv_list, p2_fpv_list, p1mlist, p2mlist, p1lrlst, p2lrlst = load_dataset(opt, 'interx', mode='2p', datamode=split)
            self.p1data.extend(p1_fpv_list)
            self.p2data.extend(p2_fpv_list)
            self.p1mdata.extend(p1mlist)
            self.p2mdata.extend(p2mlist)
            self.p1lrlst.extend(p1lrlst)
            self.p2lrlst.extend(p2lrlst)
        if self.opt.dataset_interhuman :
            p1_fpv_list, p2_fpv_list, p1mlist, p2mlist, p1lrlst, p2lrlst = load_dataset(opt, 'interhuman', mode='2p', datamode=split)
            self.p1data.extend(p1_fpv_list)
            self.p2data.extend(p2_fpv_list)
            self.p1mdata.extend(p1mlist)
            self.p2mdata.extend(p2mlist)
            self.p1lrlst.extend(p1lrlst)
            self.p2lrlst.extend(p2lrlst)
        self.p1data.extend(self.p1lrlst)
        self.p2data.extend(self.p2lrlst)
        self.mlen =len(self.p1mdata)
        print(f"Loaded {len(self.p1data)} samples.")
    def __len__(self):
        return len(self.p1data)

    def __getitem__(self, idx):
        p1lst = self.p1mdata if idx < self.mlen and random.random() < 0.5 else self.p1data  # Mirror captions without laterality at 50% probability.
        p2lst = self.p2mdata if idx < self.mlen and random.random() < 0.5 else self.p2data

        motiondic = p1lst[idx] if random.random() < 0.5 else p2lst[idx]  #(dict) #'name' 'text' 'selfmotion' 'othermotion'  ('self_text')
        name = motiondic['name'] 
        textary = motiondic['text']
        text = textary[random.randint(0, len(textary)-1)] 
        if name.startswith('M'):
            text = text.replace("\n", "").replace("left", "tmp").replace("right", "left").replace("tmp", "right").replace("clockwise", "tmp").replace("counterclockwise","clockwise").replace("tmp","counterclockwise")
        p1 = motiondic['p1'] 
        p2 = motiondic['p2']
        length = p1.shape[0]
        if random.random() < 0.5:
            p1,p2 = p2,p1
        if self.normalize:
            p1 = self.normalizer.forward(p1)
            p2 = self.normalizer.forward(p2)
        return name, text, p1, p2, length



class OnePersonDataset(data.Dataset):
    """Serve single-person motion sequences for root-predictor training.

    Each item is ``(text, motion, length)``. ``motion`` is a tensor shaped
    ``[T, J, C]`` from the selected source dataset, normally the 18-channel
    global position/velocity/rot6d/rot6d-velocity layout. ``length`` is in
    frames. One caption is sampled randomly when text conditioning is enabled;
    mirrored samples swap left/right language. ``opt.Normalize`` controls
    whether motion is returned in global-statistics z-score space.
    """
    def __init__(self, opt , split='train'):
        self.opt = opt
        self.data = []
        self.normer = MotionNormalizer('global',hand = opt.hand) 
        if self.opt.dataset_interx :
            motionlst = load_dataset(opt, 'interx',mode = '1p',datamode=split)
            self.data.extend(motionlst)

        if self.opt.dataset_interhuman :
            motionlst = load_dataset(opt, 'interhuman',mode = '1p',datamode=split)
            self.data.extend(motionlst)
        
        if self.opt.dataset_human3d :
            motionlst = load_dataset(opt, 'human3d',mode = '1p',datamode=split)
            self.data.extend(motionlst)
        print(f"Loaded {len(self.data)} samples.")
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        move = self.data[idx]       #(dict) #'name' 'text' 'motion'    
        name = move['name'] 
        text = move['text']
        motion = move['motion']
        length = motion.shape[0]
        if self.opt.text:
            text = text[random.randint(0, len(text)-1)]
            if name.startswith('M'):
                    text = text.replace("\n", "").replace("left", "tmp").replace("right", "left").replace("tmp", "right").replace("clockwise", "tmp").replace("counterclockwise","clockwise").replace("tmp","counterclockwise") 
        if self.opt.Normalize: 
            motion = self.normer.forward(motion)

        return text, motion, length

class OPADataset(OnePersonDataset):
    def __init__(self, opt , split='train'):
        super().__init__(opt, split)
        self.data_dic = {}
        for move in self.data:  # Build a stable name-to-sample lookup.
            name = move['name']
            if name not in self.data_dic:
                self.data_dic[name] = move
        print('load all action...')
        self.allact = set()
        self.act_dic = load_traindis_dict(resolve_traindis_path(prefer_new=True))

    def __len__(self):
        return len(self.newlst)
    def __getitem__(self, idx):
        act, tname,dura,gpmask = self.newlst[idx]
        move = self.data_dic[tname]       #(dict) #'name' 'text' 'motion'    
        motion = move['motion']
        length = motion.shape[0]
        start, end = seg_to_crop_bounds(dura, length, context_frames=20)
        length = end - start
        motion = motion[start:end]
        timemask = torch.ones(length, dtype=torch.bool)
        return motion, timemask, gp_to_legacy6(gpmask)
    
    def update_lst(self, act, bs, pad_to_bs=True):
        self.newlst = []
        tv = self.act_dic[act]
        for md in tv:
            if md['name'] in self.data_dic:
                self.newlst.append((act, md['name'], md['seg'], gp_to_legacy6(md['gp'])))
        if len(self.newlst) == 0:
            raise ValueError(f"No samples found for act={act} in current split.")
        if pad_to_bs:
            while len(self.newlst) < bs:
                self.newlst = self.newlst + self.newlst

class OneFrameDataset(data.Dataset):
    def __init__(self, opt , split='train',posevel = False):
        self.opt = opt
        self.opt.mode = split
        self.data = []
        if self.opt.dataset_interx :
            motionlst = load_dataset(opt, 'interx',mode = '1p',datamode=split)
            print(f"Loaded {len(motionlst)} samples from interx dataset.")
            lst = sf_process(motionlst,posevel=posevel)
            self.data.extend(lst)

        if self.opt.dataset_interhuman :
            motionlst = load_dataset(opt, 'interhuman',mode = '1p',datamode=split)
            print(f"Loaded {len(motionlst)} samples from interhuman dataset.")
            lst = sf_process(motionlst,posevel=posevel)
            self.data.extend(lst)
        
        if self.opt.dataset_human3d :
            motionlst = load_dataset(opt, 'human3d',mode = '1p',datamode=split)
            print(f"Loaded {len(motionlst)} samples from human3d dataset.")
            lst = sf_process(motionlst,posevel=posevel)
            self.data.extend(lst)
        print(f"Loaded {len(self.data)} samples.")
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        return self.data[idx]  # (J,6)
    

class OneTrajDataset(data.Dataset):
    def __init__(self, opt , split='train',downsample=4,pic = 'picture'):
        self.opt = opt
        self.data = []
        self.pic = pic
        self.downsample = downsample
        if self.opt.dataset_interx :
            motionlst = get_Traj_datav2(opt, 'interx',split = split,downsample=downsample, pic=pic)
            self.data.extend(motionlst)

        if self.opt.dataset_interhuman :
            motionlst = get_Traj_datav2(opt, 'interhuman',split = split,downsample=downsample, pic=pic)
            self.data.extend(motionlst)

        if self.opt.dataset_human3d :
            motionlst = get_Traj_datav2(opt, 'human3d',split = split,downsample=downsample, pic=pic)
            self.data.extend(motionlst)
        print(f"Loaded {len(self.data)} samples.")
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        move = self.data[idx]       #(dict) #'name' 'text' 'motion' 
        name = move['name']
        text = move['text']
        traj = move['traj']
        size = move['size']
        trajpoints = move['trajpoints']
        length = traj.shape[0]
        pointslength = trajpoints.shape[0] if self.pic == 'points' else None
        return name,text, traj, trajpoints, length, pointslength, size
    

class Embeddataset(data.Dataset):
    def __init__(self, opt , split='train'):
        self.opt = opt
        self.data = []
        if self.opt.dataset_interx :
            motionlst = get_embedd_data(opt,'interx', split=split)
            self.data.extend(motionlst)

        if self.opt.dataset_interhuman :
            motionlst = get_embedd_data(opt,'interhuman', split=split)
            self.data.extend(motionlst)

        if self.opt.dataset_human3d :
            motionlst = get_embedd_data(opt,'human3d', split=split)
            self.data.extend(motionlst)
        print(f"Loaded {len(self.data)} samples.")
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        move = self.data[idx]       #(dict) #'name' 'text' 'motion' 
        name = move['name']
        motion = move['motion']
        pos_abs = move['pos_abs']
        traj = move['traj']
        size = move['size']
        i = torch.randint(0, len(move['text']), (1,)).item()
        group_mask = move['group_mask'][i] if 'group_mask' in move else torch.ones(7)
        text = move['text'][i]
        motlen = motion.shape[0]
        if motlen >=20:
            start = torch.randint(0, motlen - 20 + 1, (1,)).item()
            motion = motion[start:start+20]
            pos_abs = pos_abs[start:start+20] 
            motlen = 20
        percent10 = int(motlen*0.1)
        dura = int(motlen*0.8)
        start = torch.randint(percent10, motlen - percent10 - dura + 1, (1,)).item()
        motion = motion[start:start+dura]
        pos_abs = pos_abs[start:start+dura]

        return name,motion, pos_abs, traj, size, group_mask, text
    
import pickle
from common.part_assign import verb2parts
class OnePersonActDataset(Embeddataset):
    def __init__(self, opt , split='train'):
        super().__init__(opt, split)
        self.data_dic = {}
        self.idxlst = []
        self.embed_dic = {}
        for move in self.data:  # Build a stable name-to-sample lookup.
            name = move['name']
            if name not in self.data_dic:
                self.data_dic[name] = move

        print('importing clip model...ViT-L/14@336px')
        import clip  # Cache action-token embeddings during dataset setup.
        clip_model, _ = clip.load("ViT-L/14@336px", device="cpu", jit=False)
        print('load all action...')
        with open(f'HumanML3D/action_dic.pkl','rb') as f:
            act_dic = pickle.load(f)
            for act in tqdm(act_dic.keys()):
                if act not in verb2parts:
                    continue
                if verb2parts[act]==[0,0,0,0,1]:
                    continue

                tk = clip.tokenize(act, truncate=True)[0,1]
                embed = clip_model.token_embedding(tk).detach().cpu()#(768,)
                self.embed_dic[act] = embed
                for motion in act_dic[act]:
                    if motion in self.data_dic:
                        self.idxlst.append((act,motion))
    def __len__(self):
        return len(self.idxlst)

    def __getitem__(self, idx):
        act,motion_name = self.idxlst[idx]    
        embedd_act = self.embed_dic[act]
        move = self.data_dic[motion_name]
        latent = move['motion']
        pos_abs = move['pos_abs']
        traj = move['traj']
        size = move['size']
        gpmask = move['group_mask']
        part2train = getpart2train(gpmask, act)
        if part2train.sum() == 0:
            print(act,motion_name)
            print('error part2train all zero!')
        return latent, pos_abs, traj, size, part2train, embedd_act

def getpart2train(gpmask, act):
    lst = [0,0,0,0,0,0]
    actmap = verb2parts[act]
    s = gpmask.shape[0]
    lst[0] = 1 if actmap[0]==1 else 0
    # lst[5] = 1 if actmap[3]==1 or actmap[4]==1 else 0
    if actmap[1]==1:
        lst[1] = 1 if gpmask[:,1].sum() > 0 else 0
        lst[2] = 1 if gpmask[:,2].sum() > 0 else 0
    if actmap[2]==1:
        lst[3] = 1 if gpmask[:,3].sum() > 0 else 0
        lst[4] = 1 if gpmask[:,4].sum() > 0 else 0
    lst = torch.tensor(lst,dtype=torch.int32)
    return lst

class OnePerBaseActDataset(OnePersonActDataset):
    def __init__(self, opt , split='train'):
        super().__init__(opt, split)
        self.need_latent = True
        self.data_dic = {}
        self.idxlst = []
        self.embed_dic = {}
        for move in self.data:  # Build a stable name-to-sample lookup.
            name = move['name']
            if name not in self.data_dic:
                self.data_dic[name] = move
        print('importing clip model...ViT-L/14@336px')
        import clip  # Cache action-token embeddings during dataset setup.
        clip_model, _ = clip.load("ViT-L/14@336px", device="cpu", jit=False)
        print('load all action...')
        with open(f'HumanML3D/action_dic.pkl','rb') as f:
            act_dic = pickle.load(f)
            for act in tqdm(act_dic.keys()):
                # if act != 'wave':
                #     continue
                if act not in verb2parts:
                    continue
                if sum(verb2parts[act][:4]) > 1 or sum(verb2parts[act][0,1,2,4])>1:
                    continue
                tk = clip.tokenize(act, truncate=True)[0,1]
                embed = clip_model.token_embedding(tk).detach().cpu()#(768,)
                self.embed_dic[act] = embed
                for motion in act_dic[act]:
                    if motion in self.data_dic:
                        self.idxlst.append((act,motion))
        print(f"OnePerBaseActDataset total {len(self.idxlst)} samples.")


class ActDataset(Embeddataset):
    def __init__(self, opt , split='train'):
        super().__init__(opt, split)
        self.need_latent = True
        self.embed_dic = {}
        print('importing clip model...ViT-L/14@336px')
        import clip  # Cache action-token embeddings during dataset setup.
        clip_model, _ = clip.load("ViT-L/14@336px", device="cpu", jit=False)
        print('load all action...')
        for act in verb2parts.keys():
            tk = clip.tokenize(act, truncate=True)[0,1]
            embed = clip_model.token_embedding(tk).detach().cpu()#(768,)
            self.embed_dic[act] = embed
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        movedic = self.data[idx]
        actss = movedic['acts']
        acts = []
        for i,p in enumerate(actss):
            if p != '':
                acts.append(i)
        if len(acts) == 0:
            acts.append(random.randint(0, len(actss)-1))
        i = acts[random.randint(0, len(acts)-1)]
        act = actss[i]
        acts = act.split(' ')
        lst = []
        for a in acts:
            if a in self.embed_dic:
                lst.append(self.embed_dic[a])
        if 'stand' not in acts:
            lst.append(self.embed_dic['stand'])
        if 'walk' not in acts:
            lst.append(self.embed_dic['walk'])
        act_emb = torch.stack(lst,dim=0)
        latent = movedic['motion']
        pos_abs = movedic['pos_abs']
        traj = movedic['traj']
        size = movedic['size']
        text = movedic['text'][i]
        gpmask = movedic['group_mask'][i]
        return latent, pos_abs, traj, size, act_emb, text,gpmask
    
class ActDisDataset(Embeddataset):
    def __init__(self, opt , split='train'):
        super().__init__(opt, split)
        self.need_latent = True
        self.data_dic = {}
        self.idxlst = []
        self.embed_dic = {}
        for move in self.data:  # Build a stable name-to-sample lookup.
            name = move['name']
            if name not in self.data_dic:
                fls = [item for sublist in move['acts'] for item in sublist]
                move['acts'] = list(set(fls))
                self.data_dic[name] = move
        print('load all action...')
        self.negdic = {}
        self.allact = set()
        with open(f'HumanML3D/action_dic.pkl','rb') as f:
            self.act_dic = pickle.load(f)
            for act in tqdm(self.act_dic.keys()):
                if act not in verb2parts or verb2parts[act]==[0,0,0,0,1]:
                    continue
                if act in ['float','type']:
                    continue
                self.negdic[act] = []
                for name in self.data_dic.keys():
                    if act not in self.data_dic[name]['acts']:
                        self.negdic[act].append(name)
                for tname in self.act_dic[act]:
                    if tname in self.data_dic:
                        self.allact.add(act)
                        self.idxlst.append((act,tname))
        self.newlst = self.idxlst.copy()
    def __len__(self):
        return len(self.newlst)
    def __getitem__(self, idx):
        if idx >= len(self.newlst):
            idx = idx % len(self.newlst)
        act, tname = self.newlst[idx]
        move = self.data_dic[tname]
        latent = move['motion']
        pos_abs = move['pos_abs']
        negname = self.negdic[act][random.randint(0, len(self.negdic[act])-1)]
        neg_move = self.data_dic[negname]
        neg_latent = neg_move['motion']
        neg_pos = neg_move['pos_abs']
        return latent, pos_abs, neg_latent, neg_pos, act
    
    def update_lst(self, act):
        self.newlst = []
        for a, tname in self.idxlst:
            if a == act:
                self.newlst.append((a, tname))
        if len(self.newlst) < 1:
            return True
        else:
            return False
        
class ActLearnDataset(Embeddataset):
    def __init__(self, opt , split='train'):
        super().__init__(opt, split)
        self.need_latent = True
        self.data_dic = {}
        self.idxlst = []
        self.embed_dic = {}
        for move in self.data:  # Build a stable name-to-sample lookup.
            name = move['name']
            if name not in self.data_dic:
                fls = [item for sublist in move['acts'] for item in sublist]
                move['acts'] = list(set(fls))
                self.data_dic[name] = move
        print('load all action...')
        self.allact = set()
        self.act_dic = load_traindis_dict(resolve_traindis_path(prefer_new=True))

    def __len__(self):
        return len(self.newlst)
    def __getitem__(self, idx):
        if idx >= len(self.newlst):
            idx = idx % len(self.newlst)
        act, tname,dura,gpmask = self.newlst[idx]
        move = self.data_dic[tname]
        T = move['motion'].shape[0]
        start = dura[0]-8 if dura[0]-8 >=0 else 0
        end = dura[1] +4 if dura[1]+4 <= T else T
        latent = move['motion'][start:end]
        pos_abs = move['pos_abs'][start:end]
        if sum(gpmask)==0:
            raise ValueError('gpmask all zero!', act, tname)
        return latent, pos_abs, act, gp_to_legacy6(gpmask)
    
    def update_lst(self, act,bs):
        self.newlst = []
        tv = self.act_dic[act]
        for md in tv:
            if md['name'] in self.data_dic:
                self.newlst.append((act, md['name'], md['seg'], md['gp']))
        while len(self.newlst) < bs:
            self.newlst = self.newlst + self.newlst
