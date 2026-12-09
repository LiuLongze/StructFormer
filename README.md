# StructFormer

Code for **StructFormer: A Transformer-Based Multi-Structure Attention Model for Solving Routing Problems**, published in *IEEE Transactions on Intelligent Transportation Systems* (2026).

StructFormer improves an initial solution through learned `k`-opt moves for the Traveling Salesman Problem (TSP) and Capacitated Vehicle Routing Problem (CVRP). It combines global centrality features, multi-view structural attention over Euclidean, embedding-similarity, and Jaccard neighborhoods, and a decoder that uses move gain and rank to guide node selection.

![StructFormer framework showing centrality features, the multi-structure attention encoder, and the contextual heuristic-integrated decoder](assets/structformer-framework.png)

*StructFormer framework from Fig. 5 of the paper.*

## Installation

Use Python 3.11 and PyTorch 2.5.1. The commands below install the CUDA 12.4 build of PyTorch. Run all commands from the repository root in your Python environment.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## Training

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --problem tsp --graph_size 100 \
  --val_dataset datasets/tsp_100.pkl --batch_size 512 --epoch_size 10240 \
  --epoch_end 200 --T_train 200 --n_step 4 --warm_up 0.25 --stall_limit 0 --run_name tsp100

CUDA_VISIBLE_DEVICES=0 python run.py --problem cvrp --graph_size 100 \
  --val_dataset datasets/cvrp_100.pkl --dummy_rate 0.2 --batch_size 600 --epoch_size 12000 \
  --epoch_end 200 --T_train 250 --n_step 5 --warm_up 0.25 --stall_limit 0 \
  --checkpoint_encoder --run_name cvrp100
```


## Testing

All commands use D2A=5 (`--val_m 5`) and 10,000 search steps.

### TSP100 and CVRP100

Each command evaluates all 10,000 instances in batches of 1,000 to limit GPU memory use.

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --eval_only --no_saving --no_tb \
  --problem tsp --graph_size 100 --load_path pre-trained/TSP-100.pt \
  --val_dataset datasets/tsp_100.pkl --val_size 10000 --val_batch_size 1000 \
  --val_m 5 --T_max 10000 --eval_actor_chunk 1000 \
  --results_file outputs/evaluations/tsp100-d2a5-t10000/validation.txt

CUDA_VISIBLE_DEVICES=0 python run.py --eval_only --no_saving --no_tb \
  --problem cvrp --graph_size 100 --dummy_rate 0.2 --load_path pre-trained/CVRP-100.pt \
  --val_dataset datasets/cvrp_100.pkl --val_size 10000 --val_batch_size 1000 \
  --val_m 5 --T_max 10000 --eval_actor_chunk 1000 \
  --results_file outputs/evaluations/cvrp100-d2a5-t10000/validation.txt
```

### TSP1000 and CVRP1000

The 100-node checkpoints are evaluated on the full uniform datasets. Each trajectory starts from a greedy solution and accepts only feasible moves that strictly reduce route length.

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --eval_only --no_saving --no_tb \
  --problem tsp --graph_size 1000 --load_path pre-trained/TSP-100.pt \
  --val_dataset datasets/tsp_1000.pkl --val_size 128 --val_batch_size 128 \
  --val_m 5 --T_max 10000 --init_val_met greedy --improve_only --eval_actor_chunk 64 \
  --results_file outputs/evaluations/tsp1000-d2a5-t10000/validation.txt

CUDA_VISIBLE_DEVICES=0 python run.py --eval_only --no_saving --no_tb \
  --problem cvrp --graph_size 1000 --dummy_rate 0.2 --load_path pre-trained/CVRP-100.pt \
  --val_dataset datasets/cvrp1000.pkl --val_size 16 --val_batch_size 16 \
  --val_m 5 --T_max 10000 --init_val_met greedy --improve_only --eval_actor_chunk 32 \
  --results_file outputs/evaluations/cvrp1000-d2a5-t10000/validation.txt
```


## Citation

```bibtex
@ARTICLE{11603829,
  author={Liu, Longze and He, Peilan and Yu, Yanwei and Jiang, Guiyuan and Sun, Yidan and Dong, Junyu and Jian, Muwei and Lam, Siew-Kei},
  journal={IEEE Transactions on Intelligent Transportation Systems},
  title={StructFormer: A Transformer-Based Multi-Structure Attention Model for Solving Routing Problems},
  year={2026},
  volume={27},
  number={9},
  pages={10718-10732},
}
```
