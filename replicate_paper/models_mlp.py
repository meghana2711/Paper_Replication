import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

def set_deterministic_seed(seed: Optional[int], deterministic: bool = True) -> Optional[torch.Generator]:
    """Sets Python, NumPy, and PyTorch random seeds and returns a seeded DataLoader generator."""
    if seed is None:
        return None
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen

class ScalingLayer(nn.Module):
    """
    Learnable diagonal scaling layer: x_out = s * x_in
    Allows soft feature selection with an elevated learning rate.
    """
    def __init__(self, num_features: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale

class NTPLinear(nn.Module):
    """
    Linear layer with Neural Tangent Parametrization (NTP):
    y = (1 / sqrt(d_in)) * W @ x + b
    Weights are initialized N(0, 1) (rescaled by data-dependent std init if applied)
    and multiplied by 1/sqrt(d_in) during forward pass.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / math.sqrt(self.in_features)
        return F.linear(x, self.weight * scale, self.bias)

class ParametricActivation(nn.Module):
    """
    Parametric Activation following Holzmuller et al. (NeurIPS 2024):
    sigma_alpha(x) = (1 - alpha) * x + alpha * sigma(x)
    where alpha is a per-channel learnable parameter initialized to 1.0,
    and sigma is 'selu' (classification) or 'mish' (regression).
    """
    def __init__(self, num_features: int, act: str = 'mish'):
        super().__init__()
        self.act = act
        self.alpha = nn.Parameter(torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act == 'selu':
            fx = F.selu(x)
        elif self.act == 'mish':
            fx = x * torch.tanh(F.softplus(x))
        else:
            raise ValueError(f"Unsupported activation: {self.act}")
        return (1.0 - self.alpha) * x + self.alpha * fx

class PBLDEmbedding(nn.Module):
    """
    Periodic Bias Linear DenseNet (PBLD) embedding for continuous numerical features:
    Maps each scalar feature x_i to a 4-dimensional embedding:
    [x_i, W^(2,i) * cos(2*pi*w^(1,i)*x_i + b^(1,i)) + b^(2,i)]
    """
    def __init__(self, num_features: int, emb_dim: int = 16, sigma: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.emb_dim = emb_dim
        # Frequencies w^(1,i) ~ N(0, sigma^2), phase b^(1,i) ~ U(-pi, pi)
        self.w1 = nn.Parameter(torch.randn(num_features, emb_dim) * sigma)
        self.b1 = nn.Parameter(math.pi * (-1.0 + 2.0 * torch.rand(num_features, emb_dim)))
        # Linear layer mapping 16 -> 3 (Kaiming-style uniform init)
        bound = 1.0 / math.sqrt(emb_dim)
        self.w2 = nn.Parameter((-1.0 + 2.0 * torch.rand(num_features, 3, emb_dim)) * bound)
        self.b2 = nn.Parameter((-1.0 + 2.0 * torch.rand(num_features, 3)) * bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b_size, n_feats = x.shape
        x_expanded = x.unsqueeze(-1) # (b_size, n_feats, 1)
        periodic = torch.cos(2.0 * math.pi * self.w1.unsqueeze(0) * x_expanded + self.b1.unsqueeze(0))
        proj = torch.matmul(self.w2.unsqueeze(0), periodic.unsqueeze(-1)).squeeze(-1) + self.b2.unsqueeze(0)
        out = torch.cat([x_expanded, proj], dim=-1)
        return out.view(b_size, n_feats * 4)

def coslog4_schedule(t: float) -> float:
    """
    4-cycle coslog schedule for learning rate:
    coslog_4(t) = 0.5 * (1 - cos(2*pi*log2(1 + 15*t)))
    """
    t = float(np.clip(t, 0.0, 1.0))
    val = 0.5 * (1.0 - math.cos(2.0 * math.pi * math.log2(1.0 + 15.0 * t)))
    return max(val, 1e-4)

def flat_cos_schedule(t: float) -> float:
    """
    flat_cos schedule for dropout and weight decay:
    flat_cos(t) = 0.5 * (1 + cos(pi * (max(1, 2t) - 1)))
    """
    t = float(np.clip(t, 0.0, 1.0))
    inner = max(1.0, 2.0 * t) - 1.0
    return 0.5 * (1.0 + math.cos(math.pi * inner))

def _empty_like_tensor(ref_tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros((ref_tensor.shape[0], 0), dtype=dtype, device=ref_tensor.device)

def _build_realmlp_optimizer(model: nn.Module, base_lr: float, base_wd: float) -> torch.optim.AdamW:
    """
    Constructs AdamW with parameter-group learning rate and weight decay factors
    matching pytabkit's RealMLP-TD defaults:
    - scaling_layer: 6.0x lr
    - pbld / parametric act / layer biases: 0.1x lr
    - layer biases: 0.0 weight decay
    """
    scaling_params, pbld_params, act_params, bias_params, weight_params = [], [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'scaling_layer' in name:
            scaling_params.append(param)
        elif 'pbld' in name:
            pbld_params.append(param)
        elif name.endswith('.alpha'):
            act_params.append(param)
        elif name.endswith('.bias'):
            bias_params.append(param)
        else:
            weight_params.append(param)

    param_groups = []
    if weight_params:
        param_groups.append({'params': weight_params, 'lr': base_lr, 'weight_decay': base_wd, 'lr_mult': 1.0, 'wd_mult': 1.0})
    if scaling_params:
        param_groups.append({'params': scaling_params, 'lr': base_lr * 6.0, 'weight_decay': base_wd, 'lr_mult': 6.0, 'wd_mult': 1.0})
    if pbld_params:
        param_groups.append({'params': pbld_params, 'lr': base_lr * 0.1, 'weight_decay': base_wd, 'lr_mult': 0.1, 'wd_mult': 1.0})
    if act_params:
        param_groups.append({'params': act_params, 'lr': base_lr * 0.1, 'weight_decay': base_wd, 'lr_mult': 0.1, 'wd_mult': 1.0})
    if bias_params:
        param_groups.append({'params': bias_params, 'lr': base_lr * 0.1, 'weight_decay': 0.0, 'lr_mult': 0.1, 'wd_mult': 0.0})

    return torch.optim.AdamW(param_groups, lr=base_lr, betas=(0.9, 0.95))

def _update_td_schedules(optimizer: torch.optim.Optimizer, base_lr: float, base_wd: float, lr_factor: float, sched_factor: float):
    for pg in optimizer.param_groups:
        pg['lr'] = base_lr * pg.get('lr_mult', 1.0) * lr_factor
        pg['weight_decay'] = base_wd * pg.get('wd_mult', 1.0) * sched_factor

class RealMLPNet(nn.Module):
    """
    PyTorch Neural Network Architecture for RealMLP-TD:
    - PBLD numerical embeddings applied strictly to continuous numerical features.
    - One-hot categorical features bypass PBLD and concatenate directly.
    - Entity embeddings for high-cardinality categorical features.
    - Diagonal Scaling layer.
    - 3 hidden layers (256 units) with NTPLinear and data-dependent init (std + he+5).
    - Parametric Activation: (1 - alpha) * x + alpha * sigma(x), with SELU (class) or Mish (reg).
    """
    def __init__(self, num_features: int, cat_cardinalities: list, out_dim: int,
                 hidden_dim: int = 256, use_pbld: bool = True, onehot_features: int = 0,
                 act: str = 'mish', plr_sigma: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.onehot_features = onehot_features
        self.use_pbld = use_pbld

        # Categorical Embeddings (large cardinality)
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(card, min(8, (card + 1) // 2)) for card in cat_cardinalities
        ])
        cat_emb_dim = sum(min(8, (card + 1) // 2) for card in cat_cardinalities)

        # Continuous Numerical Embeddings (PBLD applied ONLY to continuous features)
        if use_pbld and num_features > 0:
            self.pbld = PBLDEmbedding(num_features, emb_dim=16, sigma=plr_sigma)
            num_emb_dim = num_features * 4
        else:
            self.pbld = None
            num_emb_dim = num_features

        in_dim = num_emb_dim + onehot_features + cat_emb_dim
        self.scaling_layer = ScalingLayer(in_dim)

        # 3 Hidden Layers + Output Layer
        self.fc1 = NTPLinear(in_dim, hidden_dim)
        self.fc2 = NTPLinear(hidden_dim, hidden_dim)
        self.fc3 = NTPLinear(hidden_dim, hidden_dim)
        self.out_layer = NTPLinear(hidden_dim, out_dim)

        # Parametric activations: (1 - alpha) * x + alpha * sigma(x)
        self.act1 = ParametricActivation(hidden_dim, act=act)
        self.act2 = ParametricActivation(hidden_dim, act=act)
        self.act3 = ParametricActivation(hidden_dim, act=act)

    def _encode_inputs(self, x_num: torch.Tensor, x_cat: Optional[torch.Tensor] = None,
                       x_onehot: Optional[torch.Tensor] = None) -> torch.Tensor:
        feats = []
        if self.num_features > 0 and x_num.shape[1] > 0:
            feats.append(self.pbld(x_num) if self.pbld is not None else x_num)

        if self.onehot_features > 0 and x_onehot is not None and x_onehot.shape[1] > 0:
            feats.append(x_onehot)

        if len(self.cat_embeddings) > 0 and x_cat is not None and x_cat.shape[1] > 0:
            cat_feats = [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)]
            feats.append(torch.cat(cat_feats, dim=-1))

        x = torch.cat(feats, dim=-1) if len(feats) > 1 else feats[0]
        return self.scaling_layer(x)

    @torch.no_grad()
    def init_data_dependent(self, x_num: torch.Tensor, x_cat: Optional[torch.Tensor] = None,
                            x_onehot: Optional[torch.Tensor] = None):
        """
        Applies pytabkit's data-dependent layer-by-layer initialization on training data:
        - weight_init_mode='std': rescale N(0, 1) weights so each unit's pre-activation has unit std.
        - bias_init_mode='he+5': initialize bias as negative random 5-point simplex combination of pre-activations.
        """
        if x_num.shape[0] < 2:
            return
        h = self._encode_inputs(x_num, x_cat, x_onehot)
        layers = [(self.fc1, self.act1), (self.fc2, self.act2), (self.fc3, self.act3), (self.out_layer, None)]
        for linear, act in layers:
            # 1. weight_init_mode='std'
            scale = 1.0 / math.sqrt(linear.in_features)
            pre = F.linear(h, linear.weight * scale, bias=None)
            std = pre.std(dim=0, unbiased=False).clamp(min=1e-6)
            linear.weight.div_(std.unsqueeze(1))

            # 2. bias_init_mode='he+5'
            h_w = F.linear(h, linear.weight * scale, bias=None)
            if linear.bias is not None:
                n_simplex = 5
                idxs = torch.randint(0, h_w.shape[0], size=(h_w.shape[1], n_simplex), device=h_w.device)
                simplex_weights = torch.distributions.Exponential(1.0).sample((h_w.shape[1], n_simplex)).to(h_w.device)
                simplex_weights = simplex_weights / simplex_weights.sum(dim=1, keepdim=True)
                selected = h_w.T.gather(1, idxs)
                linear.bias.copy_(-(selected * simplex_weights).sum(dim=1))
                h = h_w + linear.bias
            else:
                h = h_w

            if act is not None:
                h = act(h)

    def forward(self, x_num: torch.Tensor, x_cat: Optional[torch.Tensor] = None,
                dropout_rate: float = 0.0, x_onehot: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self._encode_inputs(x_num, x_cat, x_onehot)

        x = self.act1(self.fc1(x))
        if dropout_rate > 0:
            x = F.dropout(x, p=dropout_rate, training=self.training)

        x = self.act2(self.fc2(x))
        if dropout_rate > 0:
            x = F.dropout(x, p=dropout_rate, training=self.training)

        x = self.act3(self.fc3(x))
        if dropout_rate > 0:
            x = F.dropout(x, p=dropout_rate, training=self.training)

        return self.out_layer(x)

class RealMLPClassifier(nn.Module):
    """
    Scikit-Learn style RealMLP-TD Classifier wrapper with PyTorch backend.
    Uses SELU parametric activation and data-dependent initialization.
    """
    def __init__(self, max_epochs: int = 256, batch_size: int = 256, base_lr: float = 0.03,
                 base_dropout: float = 0.15, base_wd: float = 0.02, label_smoothing: float = 0.1,
                 use_pbld: bool = True, act: str = 'selu', random_state: Optional[int] = 42):
        super().__init__()
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.base_lr = base_lr
        self.base_dropout = base_dropout
        self.base_wd = base_wd
        self.label_smoothing = label_smoothing
        self.use_pbld = use_pbld
        self.act = act
        self.random_state = random_state
        self.model = None
        self.classes_ = None
        self.best_state_dict = None

    def fit(self, X_num: np.ndarray, X_cat: np.ndarray, cat_cardinalities: list, y: np.ndarray,
            X_val_num: Optional[np.ndarray] = None, X_val_cat: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
            X_onehot: Optional[np.ndarray] = None, X_val_onehot: Optional[np.ndarray] = None):
        dl_gen = set_deterministic_seed(self.random_state)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        out_dim = n_classes if n_classes > 2 else 1

        y_map = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([y_map[val] for val in y], dtype=np.int64)
        y_val_idx = np.array([y_map[val] for val in y_val], dtype=np.int64) if y_val is not None else None

        if X_onehot is None:
            X_onehot = np.zeros((X_num.shape[0], 0), dtype=np.float32)
        if X_val_onehot is None and X_val_num is not None:
            X_val_onehot = np.zeros((X_val_num.shape[0], 0), dtype=np.float32)

        n_samples, n_num = X_num.shape
        n_onehot = X_onehot.shape[1]
        self.model = RealMLPNet(num_features=n_num, cat_cardinalities=cat_cardinalities,
                                out_dim=out_dim, hidden_dim=256, use_pbld=self.use_pbld,
                                onehot_features=n_onehot, act=self.act)

        X_num_t = torch.tensor(X_num, dtype=torch.float32)
        X_onehot_t = torch.tensor(X_onehot, dtype=torch.float32)
        X_cat_t = torch.tensor(X_cat, dtype=torch.int64)
        y_t = torch.tensor(y_idx, dtype=torch.int64)

        # Data-dependent weight & bias initialization (std + he+5)
        self.model.init_data_dependent(X_num_t, X_cat_t, X_onehot_t)

        optimizer = _build_realmlp_optimizer(self.model, self.base_lr, self.base_wd)

        total_steps = self.max_epochs * max(1, math.ceil(n_samples / self.batch_size))
        step_count = 0
        best_val_score = float('inf')

        dataset = torch.utils.data.TensorDataset(X_num_t, X_onehot_t, X_cat_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=dl_gen)

        for epoch in range(self.max_epochs):
            self.model.train()
            for b_num, b_oh, b_cat, b_y in loader:
                t = step_count / float(total_steps)
                lr_factor = coslog4_schedule(t)
                sched_factor = flat_cos_schedule(t)
                _update_td_schedules(optimizer, self.base_lr, self.base_wd, lr_factor, sched_factor)
                current_dropout = self.base_dropout * sched_factor

                optimizer.zero_grad()
                logits = self.model(b_num, b_cat, dropout_rate=current_dropout, x_onehot=b_oh)

                if out_dim == 1:
                    target_prob = b_y.float() * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
                    loss = F.binary_cross_entropy_with_logits(logits.squeeze(-1), target_prob)
                else:
                    loss = F.cross_entropy(logits, b_y, label_smoothing=self.label_smoothing)

                loss.backward()
                optimizer.step()
                step_count += 1

            # Validation best-epoch selection
            self.model.eval()
            with torch.no_grad():
                if X_val_num is not None and y_val_idx is not None:
                    v_num_t = torch.tensor(X_val_num, dtype=torch.float32)
                    v_oh_t = torch.tensor(X_val_onehot, dtype=torch.float32)
                    v_cat_t = torch.tensor(X_val_cat, dtype=torch.int64)
                    v_logits = self.model(v_num_t, v_cat_t, dropout_rate=0.0, x_onehot=v_oh_t)
                    if out_dim == 1:
                        preds = (torch.sigmoid(v_logits.squeeze(-1)) >= 0.5).long().numpy()
                    else:
                        preds = torch.argmax(v_logits, dim=-1).numpy()
                    val_err = np.mean(preds != y_val_idx)
                else:
                    val_err = 0.0

            if val_err <= best_val_score:
                best_val_score = val_err
                self.best_state_dict = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)

        return self

    def predict_proba(self, X_num: np.ndarray, X_cat: np.ndarray, X_onehot: Optional[np.ndarray] = None) -> np.ndarray:
        if X_onehot is None:
            X_onehot = np.zeros((X_num.shape[0], 0), dtype=np.float32)
        self.model.eval()
        with torch.no_grad():
            v_num_t = torch.tensor(X_num, dtype=torch.float32)
            v_oh_t = torch.tensor(X_onehot, dtype=torch.float32)
            v_cat_t = torch.tensor(X_cat, dtype=torch.int64)
            logits = self.model(v_num_t, v_cat_t, dropout_rate=0.0, x_onehot=v_oh_t)

            if len(self.classes_) == 2:
                p1 = torch.sigmoid(logits.squeeze(-1)).numpy()
                p0 = 1.0 - p1
                return np.vstack([p0, p1]).T
            else:
                return F.softmax(logits, dim=-1).numpy()

    def predict(self, X_num: np.ndarray, X_cat: np.ndarray, X_onehot: Optional[np.ndarray] = None) -> np.ndarray:
        probs = self.predict_proba(X_num, X_cat, X_onehot=X_onehot)
        best_idx = np.argmax(probs, axis=1)
        return self.classes_[best_idx]

class RealMLPRegressor(nn.Module):
    """
    Scikit-Learn style RealMLP-TD Regressor wrapper with PyTorch backend.
    Uses Mish parametric activation, data-dependent init, and output clamping to [y_min, y_max].
    """
    def __init__(self, max_epochs: int = 256, batch_size: int = 256, base_lr: float = 0.03,
                 base_dropout: float = 0.15, base_wd: float = 0.02, use_pbld: bool = True,
                 act: str = 'mish', clamp_output: bool = True, random_state: Optional[int] = 42):
        super().__init__()
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.base_lr = base_lr
        self.base_dropout = base_dropout
        self.base_wd = base_wd
        self.use_pbld = use_pbld
        self.act = act
        self.clamp_output = clamp_output
        self.random_state = random_state
        self.y_min = -float('inf')
        self.y_max = float('inf')
        self.model = None
        self.best_state_dict = None

    def fit(self, X_num: np.ndarray, X_cat: np.ndarray, cat_cardinalities: list, y: np.ndarray,
            X_val_num: Optional[np.ndarray] = None, X_val_cat: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
            X_onehot: Optional[np.ndarray] = None, X_val_onehot: Optional[np.ndarray] = None):
        dl_gen = set_deterministic_seed(self.random_state)
        if X_onehot is None:
            X_onehot = np.zeros((X_num.shape[0], 0), dtype=np.float32)
        if X_val_onehot is None and X_val_num is not None:
            X_val_onehot = np.zeros((X_val_num.shape[0], 0), dtype=np.float32)

        self.y_min = float(np.min(y))
        self.y_max = float(np.max(y))

        n_samples, n_num = X_num.shape
        n_onehot = X_onehot.shape[1]
        self.model = RealMLPNet(num_features=n_num, cat_cardinalities=cat_cardinalities,
                                out_dim=1, hidden_dim=256, use_pbld=self.use_pbld,
                                onehot_features=n_onehot, act=self.act)

        X_num_t = torch.tensor(X_num, dtype=torch.float32)
        X_onehot_t = torch.tensor(X_onehot, dtype=torch.float32)
        X_cat_t = torch.tensor(X_cat, dtype=torch.int64)
        y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

        # Data-dependent weight & bias initialization (std + he+5)
        self.model.init_data_dependent(X_num_t, X_cat_t, X_onehot_t)

        optimizer = _build_realmlp_optimizer(self.model, self.base_lr, self.base_wd)

        total_steps = self.max_epochs * max(1, math.ceil(n_samples / self.batch_size))
        step_count = 0
        best_val_score = float('inf')

        dataset = torch.utils.data.TensorDataset(X_num_t, X_onehot_t, X_cat_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=dl_gen)

        for epoch in range(self.max_epochs):
            self.model.train()
            for b_num, b_oh, b_cat, b_y in loader:
                t = step_count / float(total_steps)
                lr_factor = coslog4_schedule(t)
                sched_factor = flat_cos_schedule(t)
                _update_td_schedules(optimizer, self.base_lr, self.base_wd, lr_factor, sched_factor)
                current_dropout = self.base_dropout * sched_factor

                optimizer.zero_grad()
                preds = self.model(b_num, b_cat, dropout_rate=current_dropout, x_onehot=b_oh)
                loss = F.mse_loss(preds, b_y)
                loss.backward()
                optimizer.step()
                step_count += 1

            self.model.eval()
            with torch.no_grad():
                if X_val_num is not None and y_val is not None:
                    v_num_t = torch.tensor(X_val_num, dtype=torch.float32)
                    v_oh_t = torch.tensor(X_val_onehot, dtype=torch.float32)
                    v_cat_t = torch.tensor(X_val_cat, dtype=torch.int64)
                    v_preds = self.model(v_num_t, v_cat_t, dropout_rate=0.0, x_onehot=v_oh_t).squeeze(-1).numpy()
                    if self.clamp_output:
                        v_preds = np.clip(v_preds, self.y_min, self.y_max)
                    val_err = np.mean((v_preds - y_val) ** 2)
                else:
                    val_err = 0.0

            if val_err <= best_val_score:
                best_val_score = val_err
                self.best_state_dict = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)

        return self

    def predict(self, X_num: np.ndarray, X_cat: np.ndarray, X_onehot: Optional[np.ndarray] = None) -> np.ndarray:
        if X_onehot is None:
            X_onehot = np.zeros((X_num.shape[0], 0), dtype=np.float32)
        self.model.eval()
        with torch.no_grad():
            v_num_t = torch.tensor(X_num, dtype=torch.float32)
            v_oh_t = torch.tensor(X_onehot, dtype=torch.float32)
            v_cat_t = torch.tensor(X_cat, dtype=torch.int64)
            preds = self.model(v_num_t, v_cat_t, dropout_rate=0.0, x_onehot=v_oh_t).squeeze(-1).numpy()
            if self.clamp_output:
                preds = np.clip(preds, self.y_min, self.y_max)
            return preds

class StandardMLPNet(nn.Module):
    """
    Standard 3-layer MLP architecture for the ablation ladder:
    - Standard PyTorch nn.Linear (standard Kaiming/uniform initialization, NO NTP)
    - Standard categorical embeddings (NO PBLD periodic continuous embeddings)
    - NO learnable feature scaling layer
    - Standard ReLU activations
    """
    def __init__(self, num_features: int, cat_cardinalities: Optional[list] = None,
                 out_dim: int = 1, hidden_dim: int = 256, onehot_features: int = 0):
        super().__init__()
        self.num_features = num_features
        self.onehot_features = onehot_features
        self.cat_cardinalities = cat_cardinalities or []
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(card, 8) for card in self.cat_cardinalities
        ])
        total_in_dim = num_features + onehot_features + len(self.cat_cardinalities) * 8
        self.fc1 = nn.Linear(total_in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.out_layer = nn.Linear(hidden_dim, out_dim)

    def forward(self, x_num: torch.Tensor, x_cat: Optional[torch.Tensor] = None,
                dropout_rate: float = 0.0, x_onehot: Optional[torch.Tensor] = None) -> torch.Tensor:
        feats = []
        if self.num_features > 0 and x_num.shape[1] > 0:
            feats.append(x_num)
        if self.onehot_features > 0 and x_onehot is not None and x_onehot.shape[1] > 0:
            feats.append(x_onehot)
        if len(self.cat_embeddings) > 0 and x_cat is not None and x_cat.shape[1] > 0:
            cat_embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)]
            feats.extend(cat_embs)
        x = torch.cat(feats, dim=-1) if len(feats) > 1 else feats[0]

        x = F.relu(self.fc1(x))
        if dropout_rate > 0:
            x = F.dropout(x, p=dropout_rate, training=self.training)
        x = F.relu(self.fc2(x))
        if dropout_rate > 0:
            x = F.dropout(x, p=dropout_rate, training=self.training)
        x = F.relu(self.fc3(x))
        if dropout_rate > 0:
            x = F.dropout(x, p=dropout_rate, training=self.training)
        return self.out_layer(x)

class VanillaMLPClassifier(nn.Module):
    """
    Vanilla MLP Baseline Classifier (Gorishniy et al., NeurIPS 2021 style):
    - Uses StandardMLPNet (standard 3-layer MLP, standard linear layers, ReLU, NO PBLD, NO NTP).
    - Standard baseline hyperparameters: Adam (lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0).
    - Constant learning rate (no coslog4 schedule).
    - No label smoothing, no scheduled regularization.
    """
    def __init__(self, max_epochs: int = 100, batch_size: int = 256, lr: float = 1e-3, hidden_dim: int = 256,
                 random_state: Optional[int] = 42):
        super().__init__()
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.hidden_dim = hidden_dim
        self.random_state = random_state
        self.model = None
        self.classes_ = None

    def fit(self, X_num: np.ndarray, X_cat: Optional[np.ndarray] = None, cat_cardinalities: Optional[list] = None, y: Optional[np.ndarray] = None,
            X_onehot: Optional[np.ndarray] = None):
        dl_gen = set_deterministic_seed(self.random_state)
        if y is None and X_cat is not None:
            y = X_cat
            X_cat = np.zeros((X_num.shape[0], 0), dtype=np.int64)
            cat_cardinalities = []

        if X_cat is None:
            X_cat = np.zeros((X_num.shape[0], 0), dtype=np.int64)
            cat_cardinalities = []
        if cat_cardinalities is None:
            cat_cardinalities = []
        if X_onehot is None:
            X_onehot = np.zeros((X_num.shape[0], 0), dtype=np.float32)

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        out_dim = n_classes if n_classes > 2 else 1

        y_map = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([y_map[val] for val in y], dtype=np.int64)

        n_samples, n_num = X_num.shape
        n_onehot = X_onehot.shape[1]
        self.model = StandardMLPNet(num_features=n_num, cat_cardinalities=cat_cardinalities,
                                    out_dim=out_dim, hidden_dim=self.hidden_dim, onehot_features=n_onehot)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=0.0)

        X_num_t = torch.tensor(X_num, dtype=torch.float32)
        X_onehot_t = torch.tensor(X_onehot, dtype=torch.float32)
        X_cat_t = torch.tensor(X_cat, dtype=torch.int64)
        y_t = torch.tensor(y_idx, dtype=torch.int64)

        dataset = torch.utils.data.TensorDataset(X_num_t, X_onehot_t, X_cat_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=dl_gen)

        for epoch in range(self.max_epochs):
            self.model.train()
            for b_num, b_oh, b_cat, b_y in loader:
                optimizer.zero_grad()
                logits = self.model(b_num, b_cat, dropout_rate=0.0, x_onehot=b_oh)
                if out_dim == 1:
                    loss = F.binary_cross_entropy_with_logits(logits.squeeze(-1), b_y.float())
                else:
                    loss = F.cross_entropy(logits, b_y)
                loss.backward()
                optimizer.step()

        return self

    def predict_proba(self, X_num: np.ndarray, X_cat: Optional[np.ndarray] = None,
                      X_onehot: Optional[np.ndarray] = None) -> np.ndarray:
        if X_cat is None:
            X_cat = np.zeros((X_num.shape[0], 0), dtype=np.int64)
        if X_onehot is None:
            X_onehot = np.zeros((X_num.shape[0], 0), dtype=np.float32)
        self.model.eval()
        with torch.no_grad():
            v_num_t = torch.tensor(X_num, dtype=torch.float32)
            v_oh_t = torch.tensor(X_onehot, dtype=torch.float32)
            v_cat_t = torch.tensor(X_cat, dtype=torch.int64)
            logits = self.model(v_num_t, v_cat_t, dropout_rate=0.0, x_onehot=v_oh_t)
            if len(self.classes_) == 2:
                p1 = torch.sigmoid(logits.squeeze(-1)).numpy()
                p0 = 1.0 - p1
                return np.vstack([p0, p1]).T
            else:
                return F.softmax(logits, dim=-1).numpy()

    def predict(self, X_num: np.ndarray, X_cat: Optional[np.ndarray] = None,
                X_onehot: Optional[np.ndarray] = None) -> np.ndarray:
        probs = self.predict_proba(X_num, X_cat, X_onehot=X_onehot)
        best_idx = np.argmax(probs, axis=1)
        return self.classes_[best_idx]

class VanillaMLPRegressor(nn.Module):
    """
    Vanilla MLP Baseline Regressor:
    - Uses StandardMLPNet (standard 3-layer MLP, standard linear layers, ReLU, NO PBLD, NO NTP).
    - Standard baseline hyperparameters: Adam (lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0).
    - Constant learning rate (no coslog4 schedule).
    """
    def __init__(self, max_epochs: int = 100, batch_size: int = 256, lr: float = 1e-3, hidden_dim: int = 256,
                 random_state: Optional[int] = 42):
        super().__init__()
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.hidden_dim = hidden_dim
        self.random_state = random_state
        self.model = None

    def fit(self, X_num: np.ndarray, X_cat: Optional[np.ndarray] = None, cat_cardinalities: Optional[list] = None, y: Optional[np.ndarray] = None,
            X_onehot: Optional[np.ndarray] = None):
        dl_gen = set_deterministic_seed(self.random_state)
        if y is None and X_cat is not None:
            y = X_cat
            X_cat = np.zeros((X_num.shape[0], 0), dtype=np.int64)
            cat_cardinalities = []

        if X_cat is None:
            X_cat = np.zeros((X_num.shape[0], 0), dtype=np.int64)
            cat_cardinalities = []
        if cat_cardinalities is None:
            cat_cardinalities = []
        if X_onehot is None:
            X_onehot = np.zeros((X_num.shape[0], 0), dtype=np.float32)

        n_samples, n_num = X_num.shape
        n_onehot = X_onehot.shape[1]
        self.model = StandardMLPNet(num_features=n_num, cat_cardinalities=cat_cardinalities,
                                    out_dim=1, hidden_dim=self.hidden_dim, onehot_features=n_onehot)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=0.0)

        X_num_t = torch.tensor(X_num, dtype=torch.float32)
        X_onehot_t = torch.tensor(X_onehot, dtype=torch.float32)
        X_cat_t = torch.tensor(X_cat, dtype=torch.int64)
        y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

        dataset = torch.utils.data.TensorDataset(X_num_t, X_onehot_t, X_cat_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=dl_gen)

        for epoch in range(self.max_epochs):
            self.model.train()
            for b_num, b_oh, b_cat, b_y in loader:
                optimizer.zero_grad()
                preds = self.model(b_num, b_cat, dropout_rate=0.0, x_onehot=b_oh)
                loss = F.mse_loss(preds, b_y)
                loss.backward()
                optimizer.step()

        return self

    def predict(self, X_num: np.ndarray, X_cat: Optional[np.ndarray] = None,
                X_onehot: Optional[np.ndarray] = None) -> np.ndarray:
        if X_cat is None:
            X_cat = np.zeros((X_num.shape[0], 0), dtype=np.int64)
        if X_onehot is None:
            X_onehot = np.zeros((X_num.shape[0], 0), dtype=np.float32)
        self.model.eval()
        with torch.no_grad():
            v_num_t = torch.tensor(X_num, dtype=torch.float32)
            v_oh_t = torch.tensor(X_onehot, dtype=torch.float32)
            v_cat_t = torch.tensor(X_cat, dtype=torch.int64)
            return self.model(v_num_t, v_cat_t, dropout_rate=0.0, x_onehot=v_oh_t).squeeze(-1).numpy()

class MLPClassifierTD(nn.Module):
    """
    MLP-TD Classifier:
    Uses standard MLP architecture (no PBLD, no NTP, no learnable scaling)
    combined with the paper's meta-tuned training defaults (-TD):
    - AdamW (beta1=0.9, beta2=0.95, lr=0.03, wd=0.02)
    - coslog4 multi-cycle learning rate schedule
    - flat_cos schedule for weight decay and dropout
    - Label smoothing (0.1)
    - Validation-based best checkpoint restoration
    """
    def __init__(self, max_epochs: int = 100, batch_size: int = 256, base_lr: float = 0.03,
                 base_dropout: float = 0.15, base_wd: float = 0.02, label_smoothing: float = 0.1, hidden_dim: int = 256,
                 random_state: Optional[int] = 42):
        super().__init__()
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.base_lr = base_lr
        self.base_dropout = base_dropout
        self.base_wd = base_wd
        self.label_smoothing = label_smoothing
        self.hidden_dim = hidden_dim
        self.random_state = random_state
        self.model = None
        self.classes_ = None
        self.best_state_dict = None

    def fit(self, X_num: np.ndarray, X_cat: Optional[np.ndarray] = None, cat_cardinalities: Optional[list] = None, y: Optional[np.ndarray] = None,
            X_val_num: Optional[np.ndarray] = None, X_val_cat: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
            X_onehot: Optional[np.ndarray] = None, X_val_onehot: Optional[np.ndarray] = None):
        dl_gen = set_deterministic_seed(self.random_state)
        if y is None and X_cat is not None:
            y = X_cat
            X_cat = np.zeros((X_num.shape[0], 0), dtype=np.int64)
            cat_cardinalities = []

        if X_cat is None:
            X_cat = np.zeros((X_num.shape[0], 0), dtype=np.int64)
            cat_cardinalities = []
        if cat_cardinalities is None:
            cat_cardinalities = []
        if X_onehot is None:
            X_onehot = np.zeros((X_num.shape[0], 0), dtype=np.float32)
        if X_val_onehot is None and X_val_num is not None:
            X_val_onehot = np.zeros((X_val_num.shape[0], 0), dtype=np.float32)

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        out_dim = n_classes if n_classes > 2 else 1

        y_map = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([y_map[val] for val in y], dtype=np.int64)
        y_val_idx = np.array([y_map[val] for val in y_val], dtype=np.int64) if y_val is not None else None

        n_samples, n_num = X_num.shape
        n_onehot = X_onehot.shape[1]
        self.model = StandardMLPNet(num_features=n_num, cat_cardinalities=cat_cardinalities,
                                    out_dim=out_dim, hidden_dim=self.hidden_dim, onehot_features=n_onehot)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.base_lr,
                                      betas=(0.9, 0.95), weight_decay=self.base_wd)

        total_steps = self.max_epochs * max(1, math.ceil(n_samples / self.batch_size))
        step_count = 0
        best_val_score = float('inf')

        X_num_t = torch.tensor(X_num, dtype=torch.float32)
        X_onehot_t = torch.tensor(X_onehot, dtype=torch.float32)
        X_cat_t = torch.tensor(X_cat, dtype=torch.int64)
        y_t = torch.tensor(y_idx, dtype=torch.int64)

        dataset = torch.utils.data.TensorDataset(X_num_t, X_onehot_t, X_cat_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=dl_gen)

        for epoch in range(self.max_epochs):
            self.model.train()
            for b_num, b_oh, b_cat, b_y in loader:
                t = step_count / float(total_steps)
                lr_factor = coslog4_schedule(t)
                sched_factor = flat_cos_schedule(t)
                _update_td_schedules(optimizer, self.base_lr, self.base_wd, lr_factor, sched_factor)
                current_dropout = self.base_dropout * sched_factor

                optimizer.zero_grad()
                logits = self.model(b_num, b_cat, dropout_rate=current_dropout, x_onehot=b_oh)

                if out_dim == 1:
                    target_prob = b_y.float() * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
                    loss = F.binary_cross_entropy_with_logits(logits.squeeze(-1), target_prob)
                else:
                    loss = F.cross_entropy(logits, b_y, label_smoothing=self.label_smoothing)

                loss.backward()
                optimizer.step()
                step_count += 1

            if X_val_num is not None and y_val_idx is not None:
                self.model.eval()
                with torch.no_grad():
                    v_num_t = torch.tensor(X_val_num, dtype=torch.float32)
                    v_oh_t = torch.tensor(X_val_onehot, dtype=torch.float32)
                    v_cat_t = torch.tensor(X_val_cat if X_val_cat is not None else np.zeros((X_val_num.shape[0], 0)), dtype=torch.int64)
                    v_logits = self.model(v_num_t, v_cat_t, dropout_rate=0.0, x_onehot=v_oh_t)
                    if out_dim == 1:
                        preds = (torch.sigmoid(v_logits.squeeze(-1)) >= 0.5).long().numpy()
                    else:
                        preds = torch.argmax(v_logits, dim=-1).numpy()
                    val_err = np.mean(preds != y_val_idx)

                if val_err <= best_val_score:
                    best_val_score = val_err
                    self.best_state_dict = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)

        return self

    def predict_proba(self, X_num: np.ndarray, X_cat: Optional[np.ndarray] = None,
                      X_onehot: Optional[np.ndarray] = None) -> np.ndarray:
        if X_cat is None:
            X_cat = np.zeros((X_num.shape[0], 0), dtype=np.int64)
        if X_onehot is None:
            X_onehot = np.zeros((X_num.shape[0], 0), dtype=np.float32)
        self.model.eval()
        with torch.no_grad():
            v_num_t = torch.tensor(X_num, dtype=torch.float32)
            v_oh_t = torch.tensor(X_onehot, dtype=torch.float32)
            v_cat_t = torch.tensor(X_cat, dtype=torch.int64)
            logits = self.model(v_num_t, v_cat_t, dropout_rate=0.0, x_onehot=v_oh_t)
            if len(self.classes_) == 2:
                p1 = torch.sigmoid(logits.squeeze(-1)).numpy()
                p0 = 1.0 - p1
                return np.vstack([p0, p1]).T
            else:
                return F.softmax(logits, dim=-1).numpy()

    def predict(self, X_num: np.ndarray, X_cat: Optional[np.ndarray] = None,
                X_onehot: Optional[np.ndarray] = None) -> np.ndarray:
        probs = self.predict_proba(X_num, X_cat, X_onehot=X_onehot)
        best_idx = np.argmax(probs, axis=1)
        return self.classes_[best_idx]

class MLPRegressorTD(nn.Module):
    """
    MLP-TD Regressor:
    Uses standard MLP architecture (no PBLD, no NTP, no learnable scaling)
    combined with the paper's meta-tuned training defaults (-TD):
    - AdamW (beta1=0.9, beta2=0.95, lr=0.03, wd=0.02)
    - coslog4 multi-cycle learning rate schedule
    - flat_cos schedule for weight decay and dropout
    - Validation-based best checkpoint restoration
    """
    def __init__(self, max_epochs: int = 100, batch_size: int = 256, base_lr: float = 0.03,
                 base_dropout: float = 0.15, base_wd: float = 0.02, hidden_dim: int = 256,
                 random_state: Optional[int] = 42):
        super().__init__()
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.base_lr = base_lr
        self.base_dropout = base_dropout
        self.base_wd = base_wd
        self.hidden_dim = hidden_dim
        self.random_state = random_state
        self.model = None
        self.best_state_dict = None

    def fit(self, X_num: np.ndarray, X_cat: Optional[np.ndarray] = None, cat_cardinalities: Optional[list] = None, y: Optional[np.ndarray] = None,
            X_val_num: Optional[np.ndarray] = None, X_val_cat: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
            X_onehot: Optional[np.ndarray] = None, X_val_onehot: Optional[np.ndarray] = None):
        dl_gen = set_deterministic_seed(self.random_state)
        if y is None and X_cat is not None:
            y = X_cat
            X_cat = np.zeros((X_num.shape[0], 0), dtype=np.int64)
            cat_cardinalities = []

        if X_cat is None:
            X_cat = np.zeros((X_num.shape[0], 0), dtype=np.int64)
            cat_cardinalities = []
        if cat_cardinalities is None:
            cat_cardinalities = []
        if X_onehot is None:
            X_onehot = np.zeros((X_num.shape[0], 0), dtype=np.float32)
        if X_val_onehot is None and X_val_num is not None:
            X_val_onehot = np.zeros((X_val_num.shape[0], 0), dtype=np.float32)

        n_samples, n_num = X_num.shape
        n_onehot = X_onehot.shape[1]
        self.model = StandardMLPNet(num_features=n_num, cat_cardinalities=cat_cardinalities,
                                    out_dim=1, hidden_dim=self.hidden_dim, onehot_features=n_onehot)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.base_lr,
                                      betas=(0.9, 0.95), weight_decay=self.base_wd)

        total_steps = self.max_epochs * max(1, math.ceil(n_samples / self.batch_size))
        step_count = 0
        best_val_score = float('inf')

        X_num_t = torch.tensor(X_num, dtype=torch.float32)
        X_onehot_t = torch.tensor(X_onehot, dtype=torch.float32)
        X_cat_t = torch.tensor(X_cat, dtype=torch.int64)
        y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

        dataset = torch.utils.data.TensorDataset(X_num_t, X_onehot_t, X_cat_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=dl_gen)

        for epoch in range(self.max_epochs):
            self.model.train()
            for b_num, b_oh, b_cat, b_y in loader:
                t = step_count / float(total_steps)
                lr_factor = coslog4_schedule(t)
                sched_factor = flat_cos_schedule(t)
                _update_td_schedules(optimizer, self.base_lr, self.base_wd, lr_factor, sched_factor)
                current_dropout = self.base_dropout * sched_factor

                optimizer.zero_grad()
                preds = self.model(b_num, b_cat, dropout_rate=current_dropout, x_onehot=b_oh)
                loss = F.mse_loss(preds, b_y)
                loss.backward()
                optimizer.step()
                step_count += 1

            if X_val_num is not None and y_val is not None:
                self.model.eval()
                with torch.no_grad():
                    v_num_t = torch.tensor(X_val_num, dtype=torch.float32)
                    v_oh_t = torch.tensor(X_val_onehot, dtype=torch.float32)
                    v_cat_t = torch.tensor(X_val_cat if X_val_cat is not None else np.zeros((X_val_num.shape[0], 0)), dtype=torch.int64)
                    v_preds = self.model(v_num_t, v_cat_t, dropout_rate=0.0, x_onehot=v_oh_t).squeeze(-1).numpy()
                    val_err = np.mean((v_preds - y_val) ** 2)

                if val_err <= best_val_score:
                    best_val_score = val_err
                    self.best_state_dict = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)

        return self

    def predict(self, X_num: np.ndarray, X_cat: Optional[np.ndarray] = None,
                X_onehot: Optional[np.ndarray] = None) -> np.ndarray:
        if X_cat is None:
            X_cat = np.zeros((X_num.shape[0], 0), dtype=np.int64)
        if X_onehot is None:
            X_onehot = np.zeros((X_num.shape[0], 0), dtype=np.float32)
        self.model.eval()
        with torch.no_grad():
            v_num_t = torch.tensor(X_num, dtype=torch.float32)
            v_oh_t = torch.tensor(X_onehot, dtype=torch.float32)
            v_cat_t = torch.tensor(X_cat, dtype=torch.int64)
            return self.model(v_num_t, v_cat_t, dropout_rate=0.0, x_onehot=v_oh_t).squeeze(-1).numpy()
