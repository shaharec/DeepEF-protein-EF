import torch


class CFG:
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    cuda = device.type in ("cuda", "mps")
    debug = False
    if debug:
        data_path = './data/casp12_data_30/'
    else:
        data_path = './data/casp12_data_100/'
    inference_path = './data/inference_data'
    results_path = './res/results-emb/'
    seed = 42
    # Train data parameters
    homothresh = 0.9
    constraint = True
    split_train_size = 0.8
    debug_size  = 10
    sigma = 0.5 # noise std for the denoising score matching loss (16 distance dims)
    # Model parameters
    h = 0.1
    coords_emb_size = 48
    embedding_size = 20
    filters = 64
    num_layers = 3
    dropout_rate = 0.2
    model_path = "./res/trianed_models-newDecoys/"
    light_attention = True
    gaussian_coef = -0.08
    # Virtual C-beta (model/cbeta.py). "legacy" = original repo construction with the /100 bug
    # (CB ~0.015 A from CA); every existing checkpoint of this pipeline was trained on it.
    # "ideal" = correct ideal C-beta, 1.53 A from CA; use it for new training runs.
    cb_mode = "legacy"
    # PEM graph conventions (model/hydro_net.py). "legacy" = GAT reads the second half of the
    # bonded features with one-directional fully connected edges; the released checkpoint
    # data/Trained_models/25_final_model.pt needs it. "current" = GAT reads the summed distance
    # features with bidirectional edges (used by Training/train.py for new runs).
    graph_mode = "legacy"
    # Embedding projection: "none", "mlp", "low_rank"
    emb_projection = "mlp"
    emb_proj_dim = 16        # output dim of projection (integrated into GNN)
    emb_proj_hidden = 128    # hidden dim for MLP projection
    emb_proj_rank = 4        # bottleneck rank for low_rank projection
    emb_input_dim = 1024     # LLM embedding dimension
    #training parameters
    lr = 0.0001
    wd = 0.00001
    batch_size = 1
    num_workers = 8
    persistent_workers = True   # avoid worker restart overhead each epoch
    prefetch_factor = 4         # pre-load batches in background
    N = 10
    num_epochs = 50
    max_steps = None  # optional optimizer-step cap for smoke experiments
    seq_len = 350
    SM = False # score matching loss
    gradient_penalty = True
    decoy_threshold = 20
    max_grad_norm = 10.0
    clip_grad_norm = True
    reg_alpha = 0.1
    lambda_anchor = 0.01  # Huber anchor on Ejf: pulls native folded energy toward 0 (calibration)
    tau = 1.0 # temperature for InfoNCE contrastive loss
    gat_cutoff = 12.0 # Angstroms, distance cutoff for GAT edges (None = fully connected)
    model_arch = "pem"  # "pem" or "graph_transformer"
    gt_hidden_dim = 64
    gt_heads = 4
    gt_layers = 3
    gt_edge_cutoff = 12.0
    gt_edge_rbf_dim = 16
    compile_model = True  # torch.compile for kernel fusion (~10-30% speedup on PyTorch 2+)
    # defalut parameters
    torch_default_dtype = torch.float32
    precision = torch.float32
