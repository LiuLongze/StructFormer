import time
import torch
import os
from tqdm import tqdm
import random
import numpy as np
from utils.logger import log_to_screen, log_to_tb_val
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


def gather_tensor_and_concat(tensor):
    gather_t = [torch.ones_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gather_t, tensor)
    return torch.cat(gather_t)


def validate(rank, problem, agent, val_dataset, tb_logger, distributed=False, _id=None):

    opts = agent.opts
    if rank == 0: print('\nValidating...', flush=True)
    agent.eval()
    problem.eval()
    if opts.eval_only:
        torch.manual_seed(opts.seed)
        random.seed(opts.seed)
        np.random.seed(opts.seed)

    val_dataset = problem.make_dataset(size=opts.graph_size,
                                       num_samples=opts.val_size,
                                       filename=val_dataset,
                                       DUMMY_RATE=opts.dummy_rate)

    if distributed and opts.distributed:
        device = torch.device("cuda", rank)
        torch.distributed.init_process_group(backend='nccl', world_size=opts.world_size, rank=rank)
        torch.cuda.set_device(rank)
        agent.actor.to(device)
        agent.actor = torch.nn.parallel.DistributedDataParallel(agent.actor, device_ids=[rank])
        if not opts.no_tb and rank == 0:
            tb_logger = SummaryWriter(os.path.join(opts.log_dir, "{}_{}".format(opts.problem,
                                                                           opts.graph_size), opts.run_name))
        assert opts.val_batch_size % opts.world_size == 0
        train_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)
        val_dataloader = DataLoader(val_dataset, batch_size=opts.val_batch_size // opts.world_size, shuffle=False,
                                    num_workers=0,
                                    pin_memory=True,
                                    sampler=train_sampler)
    else:
        val_dataloader = DataLoader(val_dataset, batch_size=opts.val_batch_size, shuffle=False,
                                    num_workers=0,
                                    pin_memory=True)

    s_time = time.time()
    bv = []
    obj_history = []
    r = []
    for batch in tqdm(val_dataloader, desc='inference', bar_format='{l_bar}{bar:20}{r_bar}{bar:-20b}'):
        bv_, obj_history_, r_, _ = agent.rollout(problem,
                                                 T=opts.T_max,
                                                 val_m=opts.val_m,
                                                 stall_limit=opts.stall_limit,
                                                 batch=batch,
                                                 record=opts.record,
                                                 show_bar=rank == 0)
        bv.append(bv_)
        obj_history.append(obj_history_)
        r.append(r_)

    bv = torch.cat(bv, 0)
    obj_history = torch.cat(obj_history, 0)
    r = torch.cat(r, 0)

    if distributed and opts.distributed:
        dist.barrier()
        initial_cost = gather_tensor_and_concat(obj_history[:, 0, 0].contiguous())
        time_used = gather_tensor_and_concat(torch.tensor([time.time() - s_time]).cuda())
        bv = gather_tensor_and_concat(bv.contiguous())
        costs_history = gather_tensor_and_concat(obj_history[:, :, 0].contiguous())
        search_history = gather_tensor_and_concat(obj_history[:, :, 1].contiguous())
        reward = gather_tensor_and_concat(r.contiguous())
        dist.barrier()
    else:
        initial_cost = obj_history[:, 0, 0]
        time_used = torch.tensor([time.time() - s_time])
        costs_history = obj_history[:, :, 0]
        search_history = obj_history[:, :, 1]
        reward = r


    if rank == 0: log_to_screen(time_used,
                                initial_cost,
                                bv,
                                reward,
                                costs_history,
                                search_history,
                                batch_size=bv.size(0),
                                T=opts.T_max,
                                results_file=opts.results_file)


    if (not opts.no_tb) and rank == 0:
        log_to_tb_val(tb_logger,
                      time_used,
                      initial_cost,
                      bv,
                      reward,
                      costs_history,
                      search_history,
                      val_size=opts.val_size,
                      T=opts.T_max,
                      epoch=_id)


def generate_adj(batch_feature, chunk_size=0):
    if chunk_size and batch_feature.size(0) > chunk_size:
        size, nodes, _ = batch_feature.shape
        result = batch_feature.new_empty((size, nodes, nodes))
        for start in range(0, size, chunk_size):
            interval = slice(start, start + chunk_size)
            result[interval] = generate_adj(batch_feature[interval])
        return result

    bs, gs, _ = batch_feature.shape
    A = batch_feature[:, :, :, None].repeat(1, 1, 1, gs)
    B = batch_feature.transpose(1, 2)
    B = B[:, None, :, :].repeat(1, gs, 1, 1)
    x = torch.pow(A[:, :, 0, :] - B[:, :, 0, :], 2)
    y = torch.pow(A[:, :, 1, :] - B[:, :, 1, :], 2)
    adj = torch.sqrt(x + y).view(bs, gs, gs)
    return adj


def compute_similarity(a):
    if len(a.shape) == 2:
        similarity = torch.matmul(a, a.transpose(1, 0))
    elif len(a.shape) == 3:
        similarity = torch.matmul(a, a.transpose(2, 1))
    return similarity


def get_centrality(batch):
    bs = batch.size(0)
    gs = batch.size(1)
    x = batch[:, :, 0]
    y = batch[:, :, 1]
    mean_x = x.mean(dim=-1)[:, None]
    mean_y = y.mean(dim=-1)[:, None]
    centrality = torch.sqrt(torch.pow(x - mean_x, 2) + torch.pow(y - mean_y, 2))
    return centrality[:, :, None]


def normalize_feature(feature):
    bs, gs, dim = feature.shape
    mean = feature.mean(dim=1)[:, None, :]
    std = feature.std(dim=1)[:, None, :]
    feature = torch.div((feature - mean.repeat(1, gs, 1)), std.repeat(1, gs, 1))
    return feature


def get_coords(coord, rec, type='next', pre=None):
    coord_x = coord[:, :, 0]
    coord_y = coord[:, :, 1]
    if type == 'next':
        coord_nxt_x = coord_x.gather(1, rec)
        coord_nxt_y = coord_y.gather(1, rec)
        coord_res = torch.cat((coord_nxt_x[:, :, None], coord_nxt_y[:, :, None]), dim=2)
    if type == 'pre':
        coord_pre_x = coord_x.gather(1, pre[:, None])
        coord_pre_y = coord_y.gather(1, pre[:, None])
        coord_res = torch.cat((coord_pre_x[:, :, None], coord_pre_y[:, :, None]), dim=2)
    return coord_res
